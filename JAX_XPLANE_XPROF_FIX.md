# Fix: JAX (xplane) report with `xprof 2.20.1` (no TensorFlow)

This documents a fix that makes `TraceLens_generate_perf_report_jax` work on JAX
`*.xplane.pb` traces in an environment that has **only `xprof` installed (no TensorFlow)**,
which is the combination `setup.py` pins (`xprof==2.20.1`). Without it, the JAX report fails
to load/parse the trace.

## Summary

Four small robustness changes (3 in [`TraceLens/util.py`](TraceLens/util.py), 1 in
[`TraceLens/Trace2Tree/trace_to_tree.py`](TraceLens/Trace2Tree/trace_to_tree.py)) make the JAX
path work end-to-end with `xprof 2.20.1`. The output was validated against an independent manual
analysis and matches (see Validation). No TensorFlow install and no `tensorboard-plugin-profile`
are required.

## Environment

- TraceLens: `main` (commit `5463050c`, `v0.4.0-735-g5463050c`)
- xprof: `2.20.1` (the version pinned in `setup.py`)
- protobuf: `6.33.6`; Python 3.10; **TensorFlow not installed**
- Trace: JAX/XLA profiler XPlane (`profiler=xplane`), multi-host (1 file/host, 8 GPUs each)

## Symptom

`TraceLens_generate_perf_report_jax --profile_path <host>.xplane.pb` fails. Depending on the
exact state it manifests as one of:
- `RuntimeError: Trace conversion using 'xprof' returned None` (loader),
- `AttributeError: 'str' object has no attribute 'decode'`,
- `KeyError: <TraceKeys.Phase: 'ph'>`,
- `KeyError: <MetadataFields.ThreadName: 'thread_name'>` (categorizer).

## Root cause

The JAX loader converts the XPlane protobuf to a Chrome-trace JSON via xprof, requesting the
tool name `trace_viewer@^`. With `xprof 2.20.1`:
- `trace_viewer@^` and `trace_viewer@` return **None / empty**;
- only the plain **`trace_viewer`** tool returns the real data, but as a **`str`** (not `bytes`)
  and in the "classic" Chrome-trace layout.

That classic layout then trips the categorizer, which assumed (a) every event has a `ph` field
and (b) every `(pid, tid)` has a `thread_name` metadata entry.

## The fix (3 changes, all in `TraceLens/util.py`)

### 1. `DataLoader.load_data` -- use the working tool name + accept `str`

```python
# OLD
            data, _ = convert.xspace_to_tool_data([filename_path], "trace_viewer@^", {})
            data = data.decode("utf-8")  # we get bytes back from the call above

# NEW
            data, _ = convert.xspace_to_tool_data([filename_path], "trace_viewer", {})
            if isinstance(data, (bytes, bytearray)):
                data = data.decode("utf-8")  # older converters return bytes; xprof 2.20 returns str
```

### 2. `split_event_list` -- tolerate events without a `ph` field

```python
# OLD
            if (
                event[TraceEventUtils.TraceKeys.Phase]
                != TraceEventUtils.TracePhases.Metadata
            ):

# NEW
            if (
                event.get(TraceEventUtils.TraceKeys.Phase)
                != TraceEventUtils.TracePhases.Metadata
            ):
```

### 3. `get_event_category` -- tolerate `(pid, tid)` without `thread_name` metadata

```python
# OLD
            pid = event[TraceEventUtils.TraceKeys.PID]
            tid = event[TraceEventUtils.TraceKeys.TID]
            ThreadName = metadata[pid][tid][TraceEventUtils.MetadataFields.ThreadName]

# NEW
            pid = event[TraceEventUtils.TraceKeys.PID]
            tid = event[TraceEventUtils.TraceKeys.TID]
            ThreadName = (
                metadata.get(pid, {})
                .get(tid, {})
                .get(TraceEventUtils.MetadataFields.ThreadName)
            )
            if ThreadName is None:
                return "Unknown"
```

### 4. `JaxTraceToTree.build_host_call_stack_tree` -- ensure `t_end` before the call-stack loop

Some events arrive without a `t_end` field; the call-stack builder compares against
`stack[-1]["t_end"]` and raised `KeyError: 't_end'` (this blocked 3 of 5 host xplane files).
Compute `t_end = ts + dur` for any event missing it, in `build_host_call_stack_tree`:

```python
# In the `for event in events_sorted:` loop, right after `event["tree"] = True`:
            if TraceLens.util.TraceEventUtils.TraceKeys.TimeEnd not in event:
                event[TraceLens.util.TraceEventUtils.TraceKeys.TimeEnd] = (
                    event[TraceLens.util.TraceEventUtils.TraceKeys.TimeStamp]
                    + event.get("dur", 0)
                )
```

## What was NOT needed

An older internal patch note (for a pre-`v0.4.0` TraceLens + `tensorboard-plugin-profile`) also
remapped GPU PIDs (`pid < 100` -> `1001+`). That is **not** needed on `main`: the
`JaxGPUEventAnalyser` here already detects GPU events by process name (`"/device:GPU"`), so
multi-host PID remapping is handled. Likewise, no `tensorboard-plugin-profile==2.17.0` /
`protobuf==5.29.5` / TensorFlow install is needed.

## Validation

Ran on a MaxText Llama-3.1-405B FP8 host xplane (8 GPUs) and compared `gpu_timeline` +
`kernel_launchers_summary_by_category` against an independent manual interval analysis of the
same run's rocprofv3 kernel records:

| Metric | TraceLens (this fix) | Independent manual |
|--------|---------------------:|-------------------:|
| computation_time | 75.7% | 76.0% |
| exposed_comm_time | 24.2% | 23.8% |
| GEMM | 56.9% | 52.5% |
| Communication (rccl/nccl) | 25.7% | 28.3% |
| attention / TE | 9.3% | 9.4% |
| XLA fusion | 8.1% | 8.7% |

The numbers agree closely, confirming the classic `trace_viewer` format is parsed correctly
(not silently mis-categorized as "Unknown").

## Usage

```bash
TraceLens_generate_perf_report_jax \
  --profile_path /path/to/<host>.xplane.pb \
  --output_csvs_dir /path/to/out
```

Produces `gpu_timeline.csv` (compute / exposed-comm / idle overlap),
`kernel_launchers_summary_by_category.csv` (kernel categories), `gpu_events_averages.csv`,
roofline/XLA summaries, etc.
