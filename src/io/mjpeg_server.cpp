#include "io/mjpeg_server.h"

#include "orch/affinity.h"

#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace dms {

namespace {

constexpr const char* kPage =
    "<!doctype html><html><head><meta charset=utf-8><title>DMS</title>"
    "<meta name=viewport content='width=device-width'>"
    "<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif}"
    "img{display:block;max-width:100%;margin:auto}"
    "div{text-align:center;padding:8px}button{font-size:15px;margin:0 4px;padding:6px 12px}</style></head><body>"
    "<img src='/stream'>"
    "<div><button onclick=k('d')>d debug</button><button onclick=k('p')>p performance</button>"
    "<button onclick=k('c')>c recalibrate</button><button onclick=k('q')>q quit</button></div>"
    "<script>function k(c){fetch('/key?'+c)}"
    "document.onkeydown=e=>{if('dpcq'.includes(e.key))k(e.key)}</script></body></html>";

bool send_all(int fd, const void* data, size_t n) {
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

void reply(int fd, const char* status, const char* type, const std::string& body) {
    const std::string head = std::string("HTTP/1.0 ") + status + "\r\nContent-Type: " + type +
                             "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
    send_all(fd, head.data(), head.size()) && send_all(fd, body.data(), body.size());
}

void set_timeout(int fd, int opt, double s) {
    timeval tv{static_cast<time_t>(s), static_cast<suseconds_t>((s - static_cast<long>(s)) * 1e6)};
    ::setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof(tv));
}

}  // namespace

MjpegServer::MjpegServer(int port, int quality) : port_(port), quality_(quality) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("mjpeg server: socket failed");
    const int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(listen_fd_, 4) < 0) {
        ::close(listen_fd_);
        throw std::runtime_error("mjpeg server: cannot listen on port " + std::to_string(port) + ": " + std::strerror(errno));
    }
    accept_th_ = std::thread(&MjpegServer::accept_loop, this);
    send_th_ = std::thread(&MjpegServer::send_loop, this);
}

MjpegServer::~MjpegServer() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    accept_th_.join();
    send_th_.join();
    ::close(listen_fd_);
    for (int fd : clients_) ::close(fd);
}

void MjpegServer::push(const cv::Mat& bgr) {
    std::lock_guard<std::mutex> lk(mu_);
    if (clients_.empty()) return;
    if (has_) {
        ++skipped_;
        return;
    }
    bgr.copyTo(slot_);
    has_ = true;
    cv_.notify_all();
}

int MjpegServer::poll_key() {
    std::lock_guard<std::mutex> lk(mu_);
    if (keys_.empty()) return -1;
    const int k = keys_.front();
    keys_.pop_front();
    return k;
}

long MjpegServer::sent() const {
    std::lock_guard<std::mutex> lk(mu_);
    return sent_;
}

long MjpegServer::skipped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return skipped_;
}

void MjpegServer::accept_loop() {
    name_this_thread("http-accept");
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
        }
        pollfd p{listen_fd_, POLLIN, 0};
        if (::poll(&p, 1, 200) <= 0) continue;
        const int fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd >= 0) handle(fd);
    }
}

// One request per connection; only /stream keeps the socket.
void MjpegServer::handle(int fd) {
    set_timeout(fd, SO_RCVTIMEO, 1.0);
    char buf[2048];
    const ssize_t n = ::recv(fd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) {
        ::close(fd);
        return;
    }
    buf[n] = 0;
    char path[256] = "";
    if (std::sscanf(buf, "GET %255s", path) != 1) {
        reply(fd, "400 Bad Request", "text/plain", "bad request\n");
        ::close(fd);
        return;
    }
    const std::string p = path;
    if (p == "/stream") {
        // A client that stops reading gets dropped instead of stalling the stream for everyone.
        set_timeout(fd, SO_SNDTIMEO, 1.0);
        const char* head =
            "HTTP/1.0 200 OK\r\nCache-Control: no-cache\r\nConnection: close\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
        if (!send_all(fd, head, std::strlen(head))) {
            ::close(fd);
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        clients_.push_back(fd);
        return;
    }
    if (p == "/") {
        reply(fd, "200 OK", "text/html; charset=utf-8", kPage);
    } else if (p.rfind("/key?", 0) == 0 && p.size() == 6) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            keys_.push_back(static_cast<unsigned char>(p[5]));
        }
        reply(fd, "200 OK", "text/plain", "ok\n");
    } else {
        reply(fd, "404 Not Found", "text/plain", "not found\n");
    }
    ::close(fd);
}

void MjpegServer::send_loop() {
    name_this_thread("http-send");
    cv::Mat f;
    std::vector<uchar> jpg;
    const std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, quality_};
    for (;;) {
        std::vector<int> clients;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return has_ || stop_; });
            if (stop_) return;
            cv::swap(f, slot_);
            clients = clients_;
        }
        cv::imencode(".jpg", f, jpg, params);
        const std::string head =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + std::to_string(jpg.size()) + "\r\n\r\n";
        std::vector<int> dead;
        for (int fd : clients)
            if (!send_all(fd, head.data(), head.size()) || !send_all(fd, jpg.data(), jpg.size()) || !send_all(fd, "\r\n", 2))
                dead.push_back(fd);
        std::lock_guard<std::mutex> lk(mu_);
        for (int fd : dead) {
            ::close(fd);
            clients_.erase(std::remove(clients_.begin(), clients_.end(), fd), clients_.end());
        }
        has_ = false;  // only now: push() skips frames while one is being encoded / sent
        ++sent_;
    }
}

}  // namespace dms
