# Release notes

## 0.1.2

- Keep GPUs reserved while a cancellation is pending. The controller confirms the process group has exited before releasing its GPUs, and retries a forced cancellation when the worker is reachable again.
- Keep job reservations during worker connection loss and resume polling when the worker reconnects. Continue reaping jobs on draining workers.
- On controller restart, adopt interrupted dispatches that started on the worker. Close unstarted launches and release their reservations. The launcher uses `flock` from util-linux on the worker.
- Prevent exclusive jobs from acquiring GPUs with existing shared allocations.
- Commit terminal job state and GPU release in one database transaction.
