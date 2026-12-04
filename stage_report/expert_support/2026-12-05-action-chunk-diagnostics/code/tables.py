"""Render compact human-readable numeric tables from machine-readable outputs."""

import numpy as np
import pandas as pd
from core import ROOT, read


def tab(frame, cols):
    frame = frame[list(cols)].rename(columns=cols)

    def cell(v):
        if pd.isna(v):
            return "—"
        if isinstance(v, (float, np.floating)):
            return f"{v:.4f}"
        return str(v)

    return "\n".join(
        [
            "| " + " | ".join(frame.columns) + " |",
            "|" + "|".join(["---"] * len(cols)) + "|",
            *[
                "| " + " | ".join(cell(v) for v in row) + " |"
                for row in frame.itertuples(index=False, name=None)
            ],
        ]
    )


def main():
    m = read(ROOT / "metrics.json")
    c = m["closed"]
    t = [
        "# 诊断数表",
        "单位为每状态平均；随后先按 episode、再按任务汇总。单独标记的 pooled 表直接合并动作对，不使用 pair 作为推断样本。相关系数为未定义时记 —。",
    ]

    def add(title, frame, fields):
        t.extend(["## " + title, tab(pd.DataFrame(frame), fields)])

    add(
        "动作距离、有效秩和块内运动",
        c["task"],
        dict(
            task="任务",
            norm_all_rms_mean="标准化 RMS",
            raw_joint_rms_mean="关节 RMS（rad）",
            raw_grip_rms_mean="夹爪 RMS",
            eff_rank="有效秩",
            participation="PR",
            top1_var="PC1 份额",
            top3_var="PC1–3",
            top5_var="PC1–5",
            pc90="达 90% 的 PC 数",
            div_motion_joint="差异 / 当前状态运动",
            div_internal_motion_joint="差异 / 块内运动",
        ),
    )
    add(
        "轨迹进度",
        c["task_quarter"],
        dict(
            task="任务",
            quarter="四等分",
            episodes="轨迹",
            states="状态",
            norm_all_rms_mean="标准化 RMS",
            raw_joint_rms_mean="关节 RMS",
            raw_grip_rms_mean="夹爪 RMS",
            eff_rank="有效秩",
        ),
    )
    add(
        "已记录几何事件代理",
        c["task_stage"],
        dict(
            task="任务",
            stage="代理阶段",
            episodes="轨迹",
            states="状态",
            norm_all_rms_mean="标准化 RMS",
            raw_joint_rms_mean="关节 RMS",
            raw_grip_rms_mean="夹爪 RMS",
        ),
    )
    add(
        "按任务及 Critic 的分数统计",
        c["task_model"],
        dict(
            task="任务",
            model="模型",
            q_range="Range",
            q_std="SD",
            q_iqr="IQR",
            q_pair_abs="平均绝对对差",
            q_max_mean="Max−Mean",
            q_mean_min="Mean−Min",
            pearson="距离 Pearson",
            spearman="距离 Spearman",
            beta1_ess="β=1 ESS",
        ),
    )
    add(
        "同一张量上的候选次序",
        c["agreements"],
        dict(
            a="模型 A",
            b="模型 B",
            rho="ρ",
            top1="Top-1 相同",
            top4="Top-4 交集 / 4",
            top8="Top-8 交集 / 8",
        ),
    )
    steps = pd.read_csv(ROOT / "plot_data/step.csv.gz")
    keys = ["task", "group", "step"]
    end = (
        steps[steps.step.isin([1, 10])]
        .groupby(keys + ["seed"])[
            ["candidate_std", "pair_rms", "pair_norm_rms", "target_state_rms"]
        ]
        .mean()
        .groupby(keys)
        .mean()
        .reset_index()
    )
    add(
        "前缀首末步、左右臂与工作臂",
        end,
        dict(
            task="任务",
            group="子空间",
            step="步",
            candidate_std="候选平均轴 SD",
            pair_rms="平均成对 RMS",
            pair_norm_rms="标准化成对 RMS",
            target_state_rms="相对当前状态 RMS",
        ),
    )
    t.append(
        "L/R 为左右臂，active 取任务指定臂；joint 用 rad，grip 用开合命令，all 列各项统一使用冻结尺度。全部十步及原始 14 维 SD 随绘图数据提交。"
    )
    d = pd.read_csv(ROOT / "plot_data/pooled_distances.csv.gz")
    add(
        "全部动作对的 pooled 分布",
        d[d.metric.isin(["norm_all_rms", "raw_joint_rms", "raw_grip_rms"])],
        dict(
            task="任务",
            metric="指标",
            mean="均值",
            median="中位数",
            sd="SD",
            p10="P10",
            p25="P25",
            p75="P75",
            p90="P90",
            p95="P95",
            max="最大值",
        ),
    )
    aud = (
        pd.DataFrame.from_dict(m["first_shoes"], orient="index")
        .rename_axis("arm")
        .reset_index()
    )
    add(
        "Shoes 首池相对历史 Random 的坐标误差",
        aud,
        dict(
            arm="组",
            obs="同观测",
            noise="同噪声",
            byte_equal="同字节",
            joint_mae="关节 MAE（rad）",
            joint_rmse="关节 RMSE",
            joint_max="关节最大绝对差",
            grip_mae="夹爪 MAE",
            grip_rmse="夹爪 RMSE",
            grip_max="夹爪最大绝对差",
        ),
    )
    r = pd.read_csv(ROOT / "plot_data/oracle_reliability.csv")
    add(
        "逐 anchor 测量可靠性",
        r,
        dict(
            seed="场景",
            split="划分",
            phase="计划进度",
            target="目标",
            oracle_range="极差",
            oracle_std="SD",
            half_rho="分半 ρ",
            split35_median="35 种中位 ρ",
            reliable_pairs="同号对",
            holm_p="校正 p",
            action_rho="动作距离与目标差 ρ",
        ),
    )
    for split, b in m["oracle"].items():
        add(
            split + " 的有符号排序与分差",
            b["models"],
            dict(
                model="模型",
                target="目标",
                score_rho="候选排名 ρ",
                defined_rho="有效 anchor",
                delta_rho="绝对差 ρ",
                all_accuracy="非平局准确率",
                reliable_accuracy="可靠对准确率",
                defined_reliable="有可靠对 anchor",
                pooled_accuracy="pooled 准确率",
                action_r2="中心化 QD R²",
                score_linear_r2="池内线性 R²",
            ),
        )
        add(
            split + " 的动作距离四分位",
            b["distance_bins"],
            dict(
                target="目标",
                bin="四分位",
                dist="标准化 RMS",
                absolute_risk_delta="平均绝对后果差",
                max_delta="平均单池最大后果差",
                reliable_fraction="两半同号份额",
            ),
        )
        opts = pd.DataFrame(b["selection"])
        sub = opts[
            opts.policy.isin(
                [
                    "ess8",
                    "ess16",
                    "ess24",
                    "argmax",
                    "top2",
                    "top4",
                    "top8",
                    "top16",
                    "uniform",
                ]
            )
        ]
        f = sub.pivot(index="model", columns="policy", values="FSG").reset_index()
        add(
            split + " 各选择规则的 FSG（pp）",
            f,
            {
                k: k
                for k in [
                    "model",
                    "uniform",
                    "ess24",
                    "ess16",
                    "ess8",
                    "top16",
                    "top8",
                    "top4",
                    "top2",
                    "argmax",
                ]
            },
        )
    t.append(
        "逐状态原始分布与分位数见 [per_state_metrics.csv](per_state_metrics.csv)，逐阶段各 Critic 统计见 [metrics.json](metrics.json)，全部 β、ESS、KL、最大概率、Top-4 概率质量及两种期望后果见 [policies.csv](plot_data/policies.csv)。"
    )
    (ROOT / "TABLES.md").write_text("\n\n".join(t) + "\n")


if __name__ == "__main__":
    main()
