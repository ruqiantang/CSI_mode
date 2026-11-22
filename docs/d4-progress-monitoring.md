# D4 five-minute progress reports

The existing safety monitor continues checking every 60 seconds. A separate read-only
reporter checks every 300 seconds and writes validation trends without changing the
training process, configuration, checkpoints, or GPU computation.

```bash
python scripts/monitor_d4_progress.py \
  --run-dir /root/autodl-tmp/wifo/runs/d4-full-base-seed17 \
  --monitor-status /root/autodl-tmp/d4-monitor/latest.json \
  --output-dir /root/autodl-tmp/d4-monitor/progress \
  --interval 300
```

Run this in its own `screen` session; do not restart the training session. The
reporter uses the server's existing Matplotlib installation and does not import
the model or PyTorch. Only one reporter may hold the output-directory lock.

Outputs:

- `latest.json`, `latest.txt`: last successful check with Beijing timestamps.
- `checks.jsonl`: every successful check, including checks without a new epoch.
- `health.json`: whether the last reporting attempt succeeded. On a read/render
  failure, previous charts retain their original timestamps and are not new data.
- `latest.png`, `latest.html`: latest 60 epochs, raw observations and 10-epoch mean.
- `full-history.png`, `history-snapshot.json`: complete history at the last check.

Positive reduction means improvement; negative reduction means rebound. Changes
since the previous check compare two check snapshots, not necessarily adjacent
epochs. No new epoch means no new improvement value. Trend percentages compare
two non-overlapping windows of 10 epochs, not the first and last noisy observation.

Report individual task minima separately from the selected checkpoint: the latter
minimizes the mean of temporal, frequency, and random NMSE, excluding spatial.
All curves are 1,000-sample validation. Paper reference lines (temporal 0.048,
frequency 0.073; WiFo Tables 4/5, arXiv:2412.08908v2) are final-test scores and are
not a matched comparison or a target guaranteed by completing training.

The reporter stops after 200 epochs and successful final-evaluation artifacts.
It never restarts training, changes hyperparameters, shuts down the instance,
saves an SSH password, or sends chat messages. These server-side reports are not
chat notifications; automated chat delivery needs a separately supported scheduler.

## Private auto-refresh view

`scripts/d4_progress_dashboard.html` can be served as `index.html` in the report
directory. The deployed HTTP viewer binds only to the server's `127.0.0.1:19765`;
an SSH tunnel exposes it only on the local computer's `127.0.0.1:18765`. Neither
port is publicly exposed. The page refreshes every 300 seconds and flags stale
reports or a failed reporting attempt instead of presenting old data as current.

The SSH tunnel must remain connected to view the live page. Closing the tunnel
or turning off the local computer does not stop the server-side watcher or training.
The inline chat chart and locally downloaded PNGs are snapshots, not live feeds.
