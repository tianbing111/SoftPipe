#!/usr/bin/env python3
"""
summarize_results.py

从 benchmark 输出目录中提取每种方法的请求延迟、TPF、TPS、FPS 和 Accuracy，
生成结构化的汇总日志文件。

用法：
    python summarize_results.py \
        --benchmark-dir benchmark_outputs/20260423_140000 \
        --log-file benchmark_outputs/20260423_140000/benchmark_summary.log \
        --task gsm8k_llada_mini

也可以独立运行，对已有结果进行汇总：
    python summarize_results.py \
        --benchmark-dir /path/to/benchmark_outputs/xxx
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path


# 方法显示名称映射
METHOD_DISPLAY_NAMES = {
    "dmax_math": "DMax-Math",
    "llada2_mini": "LLaDA-2.0-mini",
    "hierarchy": "Hierarchical Decoding",
    "dparallel_sft": "dParallel SFT",
    "uniform_diffusion": "Uniform Diffusion Training",
}

# 方法排列顺序（固定方法 + 动态发现的 flowblock_* 方法）
METHOD_ORDER = [
    "llada2_mini",
    "hierarchy",
    "dparallel_sft",
    "uniform_diffusion",
    "dmax_math",
]


def _flowblock_sort_key(name: str):
    """flowblock 方法排序：fixed 在 gated 前，W 值升序。"""
    import re as _re
    m = _re.match(r"flowblock_(fixed|gated)_w(\d+)", name)
    if m:
        kind = 0 if m.group(1) == "fixed" else 1
        w = int(m.group(2))
        return (kind, w)
    return (2, 0)


def _make_display_name(method_key: str) -> str:
    """为 flowblock 目录名自动生成显示名称。"""
    import re as _re
    m = _re.match(r"flowblock_(fixed|gated)_w(\d+)", method_key)
    if m:
        kind = "Fixed" if m.group(1) == "fixed" else "Gated"
        return f"FlowBlock {kind} W={m.group(2)}"
    return METHOD_DISPLAY_NAMES.get(method_key, method_key)


def extract_speed_metrics(jsonl_path: str) -> dict:
    """从 rank_0.jsonl 中提取平均请求延迟、TPF、TPS、FPS。"""
    tpfs, tpss, fpss, gen_lengths, request_latencies = [], [], [], [], []

    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                tps_value = None
                gen_length = None
                if "tpf" in record:
                    tpfs.append(float(record["tpf"]))
                if "tps" in record:
                    tps_value = float(record["tps"])
                    tpss.append(tps_value)
                if "fps" in record:
                    fpss.append(float(record["fps"]))
                if "generated_length" in record:
                    gen_length = int(record["generated_length"])
                    gen_lengths.append(gen_length)

                latency = None
                for key in ("request_latency_s", "sample_time", "latency_s", "request_latency"):
                    if key in record:
                        latency = float(record[key])
                        break
                if latency is None and gen_length is not None and tps_value and tps_value > 0:
                    latency = gen_length / tps_value
                if latency is not None:
                    request_latencies.append(latency)
    except FileNotFoundError:
        return {}

    if not tpfs:
        return {}

    return {
        "avg_tpf": sum(tpfs) / len(tpfs),
        "avg_tps": sum(tpss) / len(tpss) if tpss else 0,
        "avg_fps": sum(fpss) / len(fpss) if fpss else 0,
        "avg_request_latency_s": sum(request_latencies) / len(request_latencies) if request_latencies else 0,
        "avg_gen_length": sum(gen_lengths) / len(gen_lengths) if gen_lengths else 0,
        "num_samples": len(tpfs),
        "min_tpf": min(tpfs),
        "max_tpf": max(tpfs),
        "median_tpf": sorted(tpfs)[len(tpfs) // 2],
    }


def extract_accuracy(accuracy_log_path: str) -> dict:
    """从 accuracy.log 中提取准确率和详细信息。"""
    result = {"accuracy": None, "correct": None, "total": None, "match_breakdown": {}}

    try:
        with open(accuracy_log_path, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        return result

    # 匹配 Accuracy: xx.xx%
    acc_match = re.search(r"Accuracy:\s*([\d.]+)%", content)
    if acc_match:
        result["accuracy"] = float(acc_match.group(1))

    # 匹配 Correct: xx
    correct_match = re.search(r"Correct:\s*(\d+)", content)
    if correct_match:
        result["correct"] = int(correct_match.group(1))

    # 匹配 Total: xx
    total_match = re.search(r"Total:\s*(\d+)", content)
    if total_match:
        result["total"] = int(total_match.group(1))

    # 匹配 Match breakdown
    breakdown_section = content.split("Match breakdown:")
    if len(breakdown_section) > 1:
        for line in breakdown_section[1].strip().split("\n"):
            line = line.strip()
            match = re.match(r"(\S+):\s*(\d+)", line)
            if match:
                result["match_breakdown"][match.group(1)] = int(match.group(2))

    return result


def extract_results_txt(results_txt_path: str) -> dict:
    """从 results.txt 中提取汇总性能数据（备选来源）。"""
    try:
        with open(results_txt_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return {}

    if not lines:
        return {}

    # results.txt 格式:
    # config parallel_decoding threshold prefix_look batch_size block_length
    # total_forward total_time avg_token_per_sample
    # total_fps total_tps total_tpf padded_tpf
    # mean_fps mean_tps mean_tpf
    parts = lines[-1].strip().split()
    if len(parts) >= 16:
        return {
            "total_forward": int(parts[6]),
            "total_time": float(parts[7]),
            "total_fps": float(parts[9]),
            "total_tps": float(parts[10]),
            "total_tpf": float(parts[11]),
            "mean_fps": float(parts[13]),
            "mean_tps": float(parts[14]),
            "mean_tpf": float(parts[15]),
        }
    return {}


def _try_collect_one(benchmark_path: Path, method_key: str, task: str):
    """尝试从单个方法目录中收集结果，返回 dict 或 None。"""
    method_dir = benchmark_path / method_key / task
    if not method_dir.exists():
        method_dir = benchmark_path / method_key
        if not method_dir.exists():
            return None

    jsonl_path = method_dir / "rank_0.jsonl"
    accuracy_log = method_dir / "accuracy.log"
    results_txt = method_dir / "results.txt"

    speed = extract_speed_metrics(str(jsonl_path))
    accuracy = extract_accuracy(str(accuracy_log))
    results_txt_data = extract_results_txt(str(results_txt))

    if not speed and not accuracy["accuracy"]:
        return None

    return {
        "method_key": method_key,
        "method_name": _make_display_name(method_key),
        "speed": speed,
        "accuracy": accuracy,
        "results_txt": results_txt_data,
        "method_dir": str(method_dir),
    }


def collect_method_results(benchmark_dir: str, task: str) -> list:
    """遍历 benchmark 目录收集每种方法的结果。

    收集策略：
      1. 按 METHOD_ORDER 收集已知的固定方法 (dmax_math, llada2_mini 等)。
      2. 扫描所有子目录，发现 flowblock_* 等动态方法并追加。
    两步结果合并后去重，flowblock 系列按 fixed/gated、W 值排序。
    """
    results = []
    seen_keys = set()
    benchmark_path = Path(benchmark_dir)

    # 第一步：按固定顺序收集已知方法
    for method_key in METHOD_ORDER:
        entry = _try_collect_one(benchmark_path, method_key, task)
        if entry is not None:
            results.append(entry)
            seen_keys.add(method_key)

    # 第二步：扫描所有子目录，发现动态方法（flowblock_* 等）
    flowblock_results = []
    other_results = []
    for item in sorted(benchmark_path.iterdir()):
        if not item.is_dir():
            continue
        method_key = item.name
        if method_key in seen_keys or method_key in ("__pycache__",):
            continue

        entry = _try_collect_one(benchmark_path, method_key, task)
        if entry is not None:
            if method_key.startswith("flowblock_"):
                flowblock_results.append(entry)
            else:
                other_results.append(entry)

    # flowblock 系列按 fixed/gated + W 排序
    flowblock_results.sort(key=lambda e: _flowblock_sort_key(e["method_key"]))

    # 合并：固定方法列表头部 + flowblock 系列 + 其余动态方法
    # 把 flowblock 插在 dmax_math 后面（如果有的话）
    dmax_idx = next((i for i, r in enumerate(results) if r["method_key"] == "dmax_math"), None)
    if dmax_idx is not None:
        insert_pos = dmax_idx + 1
    else:
        insert_pos = len(results)
    for fb in reversed(flowblock_results):
        results.insert(insert_pos, fb)
    results.extend(other_results)

    return results


def format_summary(results: list, benchmark_dir: str, task: str) -> str:
    """生成格式化的汇总文本。"""
    lines = []
    sep = "=" * 90

    lines.append(sep)
    lines.append(f"  GSM8K Benchmark 评估结果汇总")
    lines.append(f"  生成时间:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  评估目录:    {benchmark_dir}")
    lines.append(f"  评估任务:    {task}")
    lines.append(f"  方法数量:    {len(results)}")
    lines.append(sep)
    lines.append("")

    if not results:
        lines.append("  [WARNING] 未找到任何评估结果。")
        lines.append("")
        return "\n".join(lines)

    # ---- 汇总表格 ----
    lines.append("┌─────────────────────────────────┬──────────┬──────────┬──────────┬──────────┬──────────┬─────────┐")
    lines.append("│ Method                          │ Avg Lat  │ Avg TPF  │ Avg TPS  │ Avg FPS  │ Accuracy │ Samples │")
    lines.append("├─────────────────────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┼─────────┤")

    for r in results:
        name = r["method_name"]
        s = r["speed"]
        a = r["accuracy"]

        latency_str = f"{s['avg_request_latency_s']:.2f}" if s.get("avg_request_latency_s") else "N/A"
        tpf_str = f"{s['avg_tpf']:.2f}" if s.get("avg_tpf") else "N/A"
        tps_str = f"{s['avg_tps']:.2f}" if s.get("avg_tps") else "N/A"
        fps_str = f"{s['avg_fps']:.2f}" if s.get("avg_fps") else "N/A"
        acc_str = f"{a['accuracy']:.2f}%" if a.get("accuracy") is not None else "N/A"
        samples_str = str(s.get("num_samples", "N/A"))

        lines.append(
            f"│ {name:<31} │ {latency_str:>8} │ {tpf_str:>8} │ {tps_str:>8} │ {fps_str:>8} │ {acc_str:>8} │ {samples_str:>7} │"
        )

    lines.append("└─────────────────────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┴─────────┘")
    lines.append("")

    # ---- 每种方法的详细信息 ----
    lines.append(sep)
    lines.append("  详细结果")
    lines.append(sep)

    for r in results:
        name = r["method_name"]
        s = r["speed"]
        a = r["accuracy"]
        rt = r["results_txt"]

        lines.append("")
        lines.append(f"  ▶ {name}")
        lines.append(f"    {'─' * 50}")

        if s:
            lines.append(f"    性能指标 (来自 rank_0.jsonl, {s.get('num_samples', '?')} 样本):")
            lines.append(f"      Avg Latency(s):  {s.get('avg_request_latency_s', 0):.4f}")
            lines.append(f"      Avg TPF:         {s.get('avg_tpf', 0):.4f}")
            lines.append(f"      Min TPF:         {s.get('min_tpf', 0):.4f}")
            lines.append(f"      Max TPF:         {s.get('max_tpf', 0):.4f}")
            lines.append(f"      Median TPF:      {s.get('median_tpf', 0):.4f}")
            lines.append(f"      Avg TPS:         {s.get('avg_tps', 0):.4f}")
            lines.append(f"      Avg FPS:         {s.get('avg_fps', 0):.4f}")
            lines.append(f"      Avg Gen Length:  {s.get('avg_gen_length', 0):.1f}")

        if rt:
            lines.append(f"    汇总性能 (来自 results.txt):")
            lines.append(f"      Total Forward:   {rt.get('total_forward', 'N/A')}")
            lines.append(f"      Total Time(s):   {rt.get('total_time', 0):.2f}")
            lines.append(f"      Total TPF:       {rt.get('total_tpf', 0):.4f}")
            lines.append(f"      Mean TPF:        {rt.get('mean_tpf', 0):.4f}")
            lines.append(f"      Mean TPS:        {rt.get('mean_tps', 0):.4f}")
            lines.append(f"      Mean FPS:        {rt.get('mean_fps', 0):.4f}")

        if a.get("accuracy") is not None:
            lines.append(f"    准确率:")
            lines.append(f"      Accuracy:        {a['accuracy']:.2f}%")
            lines.append(f"      Correct/Total:   {a.get('correct', '?')}/{a.get('total', '?')}")
            if a.get("match_breakdown"):
                lines.append(f"      匹配方式分布:")
                for method, count in sorted(a["match_breakdown"].items(), key=lambda x: -x[1]):
                    lines.append(f"        {method}: {count}")

        lines.append(f"    结果目录: {r['method_dir']}")

    lines.append("")
    lines.append(sep)
    lines.append(f"  汇总完成: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(sep)

    return "\n".join(lines)


def format_json_summary(results: list, benchmark_dir: str, task: str) -> dict:
    """生成 JSON 格式的汇总数据（方便程序化读取）。"""
    summary = {
        "timestamp": datetime.now().isoformat(),
        "benchmark_dir": benchmark_dir,
        "task": task,
        "methods": [],
    }

    for r in results:
        s = r["speed"]
        a = r["accuracy"]
        entry = {
            "method": r["method_name"],
            "method_key": r["method_key"],
            "avg_request_latency_s": round(s.get("avg_request_latency_s", 0), 4) if s else None,
            "avg_tpf": round(s.get("avg_tpf", 0), 4) if s else None,
            "avg_tps": round(s.get("avg_tps", 0), 4) if s else None,
            "avg_fps": round(s.get("avg_fps", 0), 4) if s else None,
            "accuracy": round(a["accuracy"], 4) if a.get("accuracy") is not None else None,
            "correct": a.get("correct"),
            "total": a.get("total"),
            "num_samples": s.get("num_samples") if s else None,
        }
        summary["methods"].append(entry)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="汇总 GSM8K Benchmark 评估结果，提取请求延迟/TPF/TPS/FPS/Accuracy 指标"
    )
    parser.add_argument(
        "--benchmark-dir",
        required=True,
        help="benchmark 输出的根目录",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="汇总日志输出路径（默认为 benchmark-dir/benchmark_summary.log）",
    )
    parser.add_argument(
        "--task",
        default="gsm8k_llada_mini",
        help="评估任务名称（对应子目录名），默认 gsm8k_llada_mini",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="可选：将结果以 JSON 格式导出到指定文件",
    )
    args = parser.parse_args()

    benchmark_dir = os.path.abspath(args.benchmark_dir)
    log_file = args.log_file or os.path.join(benchmark_dir, "benchmark_summary.log")

    if not os.path.isdir(benchmark_dir):
        print(f"[ERROR] 目录不存在: {benchmark_dir}", file=sys.stderr)
        sys.exit(1)

    # 收集结果
    results = collect_method_results(benchmark_dir, args.task)

    # 生成文本汇总
    summary_text = format_summary(results, benchmark_dir, args.task)

    # 输出到终端
    print(summary_text)

    # 写入日志文件
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"\n汇总日志已保存到: {log_file}")

    # 可选：输出 JSON
    json_output = args.json_output or os.path.join(benchmark_dir, "benchmark_summary.json")
    json_data = format_json_summary(results, benchmark_dir, args.task)
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"JSON 汇总已保存到: {json_output}")


if __name__ == "__main__":
    main()
