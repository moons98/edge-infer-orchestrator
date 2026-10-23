// Worker / Mailbox behaviour the pipeline relies on. Run: ./build/test_orch
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "orch/mailbox.h"
#include "orch/model_stat.h"
#include "orch/trace.h"
#include "orch/worker.h"

using namespace dms;
using namespace std::chrono_literals;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    {
        Worker w("w");
        std::vector<int> order;
        for (int i = 0; i < 5; ++i) w.post([&, i] { order.push_back(i); });
        w.wait_idle();
        check(order == std::vector<int>({0, 1, 2, 3, 4}), "jobs run in FIFO order");
    }
    {
        Worker w("w");
        std::atomic<bool> release{false};
        w.post([&] { while (!release) std::this_thread::sleep_for(1ms); });
        std::this_thread::sleep_for(10ms);
        const bool taken = w.try_post([] {});
        release = true;
        w.wait_idle();
        const bool taken_idle = w.try_post([] {});
        w.wait_idle();
        check(!taken, "try_post refuses while a job is running");
        check(taken_idle, "try_post accepts when idle");
    }
    {
        Worker w("w");
        std::thread::id job_thread, inner_thread;
        w.run_sync([&] {
            job_thread = std::this_thread::get_id();
            w.run_sync([&] { inner_thread = std::this_thread::get_id(); });  // must not deadlock
        });
        check(job_thread != std::this_thread::get_id(), "run_sync runs on the worker thread");
        check(inner_thread == job_thread, "nested run_sync on the same worker runs inline");
    }
    {
        Worker w("w");
        bool thrown = false;
        try {
            w.run_sync([] { throw std::runtime_error("boom"); });
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        w.post([] { throw std::runtime_error("posted job error (expected in this test)"); });
        bool alive = false;
        w.run_sync([&] { alive = true; });
        check(thrown, "run_sync rethrows the job's exception");
        check(alive, "worker survives a throwing posted job");
    }
    {
        // Two workers = two devices: jobs overlap. Same worker: they serialize.
        Worker a("a"), b("b");
        auto t0 = std::chrono::steady_clock::now();
        a.post([] { std::this_thread::sleep_for(50ms); });
        b.post([] { std::this_thread::sleep_for(50ms); });
        a.wait_idle();
        b.wait_idle();
        const double par = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t0 = std::chrono::steady_clock::now();
        a.post([] { std::this_thread::sleep_for(50ms); });
        a.post([] { std::this_thread::sleep_for(50ms); });
        a.wait_idle();
        const double ser = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check(par < 0.09, "different workers run in parallel");
        check(ser >= 0.1, "same worker runs jobs one at a time");
    }
    {
        Mailbox<int> m;
        check(!m.get(), "empty mailbox has no value");
        m.put(1, {0.10, 3, 0}, 0);
        m.put(2, {0.20, 6, 0}, 0);
        const auto v = m.get();
        check(v && v->value == 2 && v->seq == 6 && v->frame_t == 0.20, "mailbox keeps only the newest value with its stamp");
        m.clear();
        check(!m.get(), "clear empties the mailbox");
    }
    {
        Mailbox<long> m;
        Worker writer("writer");
        writer.post([&] {
            for (long i = 0; i < 20000; ++i) m.put(i, {i * 1e-3, i, 0}, 0);
        });
        bool consistent = true;
        for (int i = 0; i < 20000; ++i)
            if (auto v = m.get(); v && v->value != v->seq) consistent = false;
        writer.wait_idle();
        check(consistent, "reads never see a value torn from its stamp");
    }
    {
        Trace tr(true);
        Worker w("GPU");
        w.run_sync([&] { TraceScope s(&tr, "GPU", "landmark", 7); });
        const std::string path = "/tmp/test_orch_trace.json";
        tr.write_json(path);
        FILE* f = std::fopen(path.c_str(), "r");
        char buf[512] = {};
        const size_t n = f ? std::fread(buf, 1, sizeof(buf) - 1, f) : 0;
        if (f) std::fclose(f);
        const std::string s(buf, n);
        check(s.find("\"landmark\"") != std::string::npos && s.find("\"seq\":7") != std::string::npos,
              "trace json has the event");
    }
    {
        // Webcam-like frame times: 30 fps on average, 32 / 36 ms apart.
        auto runs_over = [](double hz) {
            ModelStat st;
            st.target_hz = hz;
            int runs = 0;
            double t = 0;
            for (int i = 0; i < 300; ++i) {
                if (st.due(t)) st.record(t, 0, 1, 0, 0), ++runs;
                t += i % 2 ? 0.0346 : 0.0320;
            }
            return runs;
        };
        check(runs_over(30) >= 298, "30 Hz runs on (nearly) every frame of a jittery 30 fps source");
        const int r5 = runs_over(5);
        check(r5 >= 49 && r5 <= 51, "5 Hz runs 5 times a second on a 30 fps source");
        const int r15 = runs_over(15);
        check(r15 >= 148 && r15 <= 152, "15 Hz runs on every other frame");
        // Forced runs on every frame for 2 s (detector while there is no face), then scheduled:
        // the next scheduled run comes within 1.25 periods, not seconds later.
        ModelStat st;
        st.target_hz = 5;
        double t = 0;
        for (; t < 2.0; t += 1.0 / 30) st.record(t, 0, 1, 0, 0);
        const double last = t - 1.0 / 30;
        while (!st.due(t)) t += 1.0 / 30;
        check(t - last <= 0.25 + 1e-6, "runs outside the schedule do not push the next slot away");
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
