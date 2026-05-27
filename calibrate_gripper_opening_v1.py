#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G2 / Genie 夹爪开度标定脚本

用途：
  1. 分别记录左右夹爪“空夹闭合”和“夹住铝型条闭合”时的 position / effort / err_code
  2. 自动保存 CSV + JSON 日志
  3. 后续用于给主抓取脚本 v48 设置“空抓 / 夹到料”的夹爪开度阈值

运行前：
  cd /data/robot_test
  source /home/agi/app/env.sh

示例：
  python3 calibrate_gripper_opening_v1.py --arm both --trials 5

注意：
  本脚本只控制夹爪开合，不控制手臂移动。
  做“夹料测试”时，请人工把铝型条放到夹爪合适位置，再按回车。
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime

import agibot_gdk


GRIPPER_OPEN_POS = -0.78
GRIPPER_CLOSE_POS = 0.00

DEFAULT_LOG_DIR = "/data/robot_test/gripper_calib_logs"


def now_ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class Tee:
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def setup_log(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    ts = now_ts()
    txt_path = os.path.join(log_dir, f"gripper_calib_{ts}.log")
    f = open(txt_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.__stdout__, f)
    sys.stderr = Tee(sys.__stderr__, f)
    print(f"[日志] 文本日志: {txt_path}")
    return ts, txt_path, f


def gripper_cmd(robot, arm, cmd_pos, wait_s=0.6):
    """
    直接发送 omnipicker 位置命令。
    当前 G2 夹爪范围：
      张开: -0.78
      闭合:  0.00
    """
    tool = "left_tool" if arm == "left" else "right_tool"

    js = agibot_gdk.JointStates()
    js.group = tool
    js.target_type = "omnipicker"

    j = agibot_gdk.JointState()
    j.position = float(cmd_pos)

    js.states = [j]
    js.nums = 1

    robot.move_ee_pos(js)
    time.sleep(wait_s)


def read_gripper_state(robot, arm):
    """
    读取夹爪状态。
    返回 dict:
      position, effort, err_code, raw
    """
    es = robot.get_end_state()
    key = "left_end_state" if arm == "left" else "right_end_state"
    end_states = es.get(key, {}).get("end_states", [])

    if not end_states:
        return {
            "position": None,
            "effort": None,
            "err_code": None,
            "raw": es,
        }

    e0 = end_states[0]
    return {
        "position": e0.get("position", None),
        "effort": e0.get("effort", None),
        "err_code": e0.get("err_code", None),
        "raw": e0,
    }


def read_gripper_state_average(robot, arm, samples=5, interval=0.12):
    rows = []
    for i in range(samples):
        try:
            st = read_gripper_state(robot, arm)
            rows.append(st)
        except Exception as e:
            rows.append({
                "position": None,
                "effort": None,
                "err_code": f"read_error:{e}",
                "raw": None,
            })
        time.sleep(interval)

    def valid_float(name):
        vals = []
        for r in rows:
            v = r.get(name)
            try:
                if v is not None:
                    vals.append(float(v))
            except Exception:
                pass
        return vals

    pos_vals = valid_float("position")
    eff_vals = valid_float("effort")

    avg = {
        "position_mean": statistics.mean(pos_vals) if pos_vals else None,
        "position_min": min(pos_vals) if pos_vals else None,
        "position_max": max(pos_vals) if pos_vals else None,
        "effort_mean": statistics.mean(eff_vals) if eff_vals else None,
        "effort_min": min(eff_vals) if eff_vals else None,
        "effort_max": max(eff_vals) if eff_vals else None,
        "err_codes": [r.get("err_code") for r in rows],
        "samples": rows,
    }
    return avg


def fmt(v, nd=5):
    if v is None:
        return "None"
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def run_trial(robot, arm, condition, trial_idx, read_samples, wait_after_close, wait_after_open):
    """
    condition:
      empty: 空夹
      object: 人工放铝型条后闭合
    """
    print(f"\n[{arm}] {condition} trial {trial_idx}: 先张开夹爪")
    gripper_cmd(robot, arm, GRIPPER_OPEN_POS, wait_s=wait_after_open)

    if condition == "empty":
        print(f"[{arm}] 空夹测试：请确认夹爪中没有物体。")
    else:
        print(f"[{arm}] 夹料测试：请把一根铝型条放到夹爪中，保持手远离运动部件。")

    input("确认安全后按回车闭合夹爪...")

    print(f"[{arm}] 闭合夹爪 -> {GRIPPER_CLOSE_POS:.2f}")
    gripper_cmd(robot, arm, GRIPPER_CLOSE_POS, wait_s=wait_after_close)

    avg = read_gripper_state_average(robot, arm, samples=read_samples)

    print(
        f"[{arm}] {condition} trial {trial_idx} 结果: "
        f"pos_mean={fmt(avg['position_mean'])} "
        f"pos_range=[{fmt(avg['position_min'])}, {fmt(avg['position_max'])}] "
        f"effort_mean={fmt(avg['effort_mean'])} "
        f"effort_range=[{fmt(avg['effort_min'])}, {fmt(avg['effort_max'])}] "
        f"err={avg['err_codes']}"
    )

    # 测完张开，方便下一次放料/取料
    print(f"[{arm}] 张开夹爪，准备下一次")
    gripper_cmd(robot, arm, GRIPPER_OPEN_POS, wait_s=wait_after_open)

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "arm": arm,
        "condition": condition,
        "trial": trial_idx,
        "position_mean": avg["position_mean"],
        "position_min": avg["position_min"],
        "position_max": avg["position_max"],
        "effort_mean": avg["effort_mean"],
        "effort_min": avg["effort_min"],
        "effort_max": avg["effort_max"],
        "err_codes": json.dumps(avg["err_codes"], ensure_ascii=False),
        "samples_json": json.dumps(avg["samples"], ensure_ascii=False),
    }
    return row


def summarize(rows):
    print("\n" + "=" * 70)
    print("标定结果汇总")
    print("=" * 70)

    by_key = {}
    for r in rows:
        key = (r["arm"], r["condition"])
        by_key.setdefault(key, []).append(r)

    summary = {}
    for (arm, condition), items in sorted(by_key.items()):
        pos = []
        eff = []
        for it in items:
            try:
                if it["position_mean"] is not None:
                    pos.append(float(it["position_mean"]))
            except Exception:
                pass
            try:
                if it["effort_mean"] is not None:
                    eff.append(float(it["effort_mean"]))
            except Exception:
                pass

        s = {
            "position_mean_of_trials": statistics.mean(pos) if pos else None,
            "position_min_of_trials": min(pos) if pos else None,
            "position_max_of_trials": max(pos) if pos else None,
            "effort_mean_of_trials": statistics.mean(eff) if eff else None,
            "effort_min_of_trials": min(eff) if eff else None,
            "effort_max_of_trials": max(eff) if eff else None,
            "n": len(items),
        }
        summary[f"{arm}_{condition}"] = s

        print(
            f"{arm:5s} {condition:6s} | "
            f"pos_mean={fmt(s['position_mean_of_trials'])} "
            f"pos_range=[{fmt(s['position_min_of_trials'])}, {fmt(s['position_max_of_trials'])}] "
            f"effort_mean={fmt(s['effort_mean_of_trials'])} "
            f"n={s['n']}"
        )

    print("\n建议你重点看：")
    print("  1. empty 空夹 position_mean")
    print("  2. object 夹料 position_mean")
    print("  3. 两者差值是否稳定")
    print("如果 object 的 position 明显比 empty 更偏离闭合极限，就可以作为 v48 的夹持判断阈值。")

    return summary


def main():
    ap = argparse.ArgumentParser(description="G2 夹爪开度标定：空夹 vs 夹铝型条")
    ap.add_argument("--arm", choices=["left", "right", "both"], default="both")
    ap.add_argument("--trials", type=int, default=3, help="每种条件重复次数")
    ap.add_argument("--read-samples", type=int, default=5, help="每次闭合后读取状态次数")
    ap.add_argument("--wait-close", type=float, default=0.8, help="闭合后等待稳定时间")
    ap.add_argument("--wait-open", type=float, default=0.6, help="张开后等待稳定时间")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument("--skip-empty", action="store_true", help="跳过空夹测试")
    ap.add_argument("--skip-object", action="store_true", help="跳过夹料测试")
    args = ap.parse_args()

    ts, txt_path, log_file = setup_log(args.log_dir)

    csv_path = os.path.join(args.log_dir, f"gripper_calib_{ts}.csv")
    json_path = os.path.join(args.log_dir, f"gripper_calib_{ts}.json")

    arms = ["left", "right"] if args.arm == "both" else [args.arm]

    print("=" * 70)
    print("G2 / Genie 夹爪开度标定")
    print("=" * 70)
    print(f"arms={arms} trials={args.trials} read_samples={args.read_samples}")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("")
    print("安全提醒：")
    print("  - 本脚本只控制夹爪，不移动手臂。")
    print("  - 放铝型条时，手指不要放在夹爪闭合路径上。")
    print("  - 每次闭合前都会等待你按回车确认。")
    print("")

    rows = []

    try:
        print("[GDK] 初始化中...")
        agibot_gdk.gdk_init()
        robot = agibot_gdk.Robot()
        time.sleep(1.0)
        print("[GDK] 初始化完成")

        for arm in arms:
            print("\n" + "#" * 70)
            print(f"开始标定 {arm} 夹爪")
            print("#" * 70)

            # 先张开
            try:
                gripper_cmd(robot, arm, GRIPPER_OPEN_POS, wait_s=args.wait_open)
            except Exception as e:
                print(f"[{arm}] 初始张开失败: {e}")

            if not args.skip_empty:
                for i in range(1, args.trials + 1):
                    row = run_trial(
                        robot,
                        arm,
                        "empty",
                        i,
                        read_samples=args.read_samples,
                        wait_after_close=args.wait_close,
                        wait_after_open=args.wait_open,
                    )
                    rows.append(row)

            if not args.skip_object:
                print("\n" + "-" * 70)
                print(f"[{arm}] 接下来做夹料测试。请准备一根铝型条。")
                print("-" * 70)
                for i in range(1, args.trials + 1):
                    row = run_trial(
                        robot,
                        arm,
                        "object",
                        i,
                        read_samples=args.read_samples,
                        wait_after_close=args.wait_close,
                        wait_after_open=args.wait_open,
                    )
                    rows.append(row)

            # 最后张开
            try:
                gripper_cmd(robot, arm, GRIPPER_OPEN_POS, wait_s=args.wait_open)
            except Exception:
                pass

        # 保存 CSV
        if rows:
            fieldnames = [
                "timestamp",
                "arm",
                "condition",
                "trial",
                "position_mean",
                "position_min",
                "position_max",
                "effort_mean",
                "effort_min",
                "effort_max",
                "err_codes",
                "samples_json",
            ]
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        summary = summarize(rows)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "args": vars(args),
                    "rows": rows,
                    "summary": summary,
                    "log_path": txt_path,
                    "csv_path": csv_path,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        print("\n保存完成：")
        print(f"  TXT : {txt_path}")
        print(f"  CSV : {csv_path}")
        print(f"  JSON: {json_path}")

    except KeyboardInterrupt:
        print("\n[用户中断] 标定提前结束")
    finally:
        try:
            agibot_gdk.gdk_release()
            print("[GDK] 已释放")
        except Exception:
            pass
        try:
            log_file.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()