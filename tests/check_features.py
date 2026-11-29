# -*- coding: utf-8 -*-
"""4.2 自检：特征工程/切分模块（src/features.py）。

验收相关：
- **切分不泄漏**：同一个 key（group_id 或特征类）只出现在一份；
- **特征等价类**：相同特征向量必须同类，微小差异（<1e-9）合并、可见差异不合并；
- **相关性/方差分解**在已知合成数据上必须给出正确值（不是"能跑就行"）；
- 输入校验：坏 fractions / 非整数 key / 负 seed / 长度不符都必须 ValueError。

运行：python tests/check_features.py   # 期望 exit 0
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import (SCALE_FEATURES, assert_no_group_leak, build_matrix,  # noqa: E402
                      class_id, group_variance_ratio, load_dataset, pearson_spearman,
                      split_by_group, split_by_key)

failures: list[str] = []
COUNTS = {"disc": 0, "base": 0, "meta": 0}


def ok(label: str, cond: bool, detail: str = "", *, kind: str = "disc") -> None:
    COUNTS[kind] += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}{('   ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def raises(fn, detail: str = "") -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def main() -> int:
    print("=" * 78)
    print("4.2 自检：features.py（切分/特征/相关性）")
    print("=" * 78)

    # ---------------------------------------------------------------- 切分
    print("\n[① 切分：按 key 分组，不泄漏、可复现]")
    rng = np.random.default_rng(0)
    key = np.repeat(np.arange(200), 5)          # 200 组 × 5 行
    rng.shuffle(key)
    tr, va, te = split_by_key(key, fractions=(0.7, 0.15, 0.15), seed=0)
    allrows = np.sort(np.concatenate([tr, va, te]))
    ok("三份合起来覆盖全部行且不重", np.array_equal(allrows, np.arange(key.size)))
    ok("三份行数之和 = 总行数", len(tr) + len(va) + len(te) == key.size)
    sets = [set(int(k) for k in np.unique(key[i])) for i in (tr, va, te)]
    ok("train/val/test 的 key 集合两两不交",
       not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]))
    ok("无空份", len(tr) > 0 and len(va) > 0 and len(te) > 0)

    tr2, va2, te2 = split_by_key(key, fractions=(0.7, 0.15, 0.15), seed=0)
    ok("同 seed 两次切分逐位相同",
       np.array_equal(tr, tr2) and np.array_equal(va, va2) and np.array_equal(te, te2))
    tr3, _, _ = split_by_key(key, fractions=(0.7, 0.15, 0.15), seed=1)
    ok("换 seed 切分不同", not np.array_equal(tr, tr3))
    ok("split_by_group 与 split_by_key 一致",
       all(np.array_equal(a, b) for a, b in zip(split_by_group(key, seed=0), (tr, va, te))))

    # 组大小不均衡时也不能把一组劈开
    key2 = np.array([0] * 60 + [1] * 20 + [2] * 10 + [3] * 10)
    tr4, va4, te4 = split_by_key(key2, seed=3)
    ok("不均衡组：没有组被劈成两半",
       all(len(set(key2[i]) & set(key2[j])) == 0 for i, j in ((tr4, va4), (tr4, te4), (va4, te4))))
    ok("不均衡组：总数守恒", len(tr4) + len(va4) + len(te4) == key2.size)

    # 校验
    ok("fractions 只有 2 项 -> ValueError", raises(lambda: split_by_key(key, fractions=(0.8, 0.2))))
    ok("fractions 和 !=1 -> ValueError", raises(lambda: split_by_key(key, fractions=(0.7, 0.15, 0.2))))
    ok("fractions 含 0 -> ValueError", raises(lambda: split_by_key(key, fractions=(1.0, 0.0, 0.0))))
    ok("fractions 含负数 -> ValueError", raises(lambda: split_by_key(key, fractions=(1.2, -0.1, -0.1))))
    ok("key 是二维 -> ValueError", raises(lambda: split_by_key(np.zeros((4, 2), dtype=int))))
    ok("key 非整数 -> ValueError", raises(lambda: split_by_key(np.array([0.0, 1.0]))))
    ok("key 为空 -> ValueError", raises(lambda: split_by_key(np.array([], dtype=int))))
    ok("seed 为负 -> ValueError", raises(lambda: split_by_key(key, seed=-1)))
    ok("seed 非整数 -> ValueError", raises(lambda: split_by_key(key, seed=1.5)))

    # 泄漏检测器本身要能红
    bad_tr = np.array([0, 1, 2])
    bad_te = np.array([2, 3])
    ok("assert_no_group_leak 能抓出重叠 key",
       raises(lambda: assert_no_group_leak(np.array([0]), np.array([3]), np.array([2]),
                                           np.array([0, 0, 0, 1, 1])),
              "key 0 同时出现在 train 与 test"))
    ok("assert_no_group_leak 对干净切分不抛",
       raises(lambda: assert_no_group_leak(np.array([0]), np.array([1]), np.array([2]),
                                           np.array([0, 1, 2])), "clean") is False)

    # ---------------------------------------------------------- 特征等价类
    print("\n[② 特征等价类：相同向量必须同类]")
    F = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0 + 1e-12], [3.0, 4.0]])
    c = class_id(F)
    ok("逐元素相同的行同类", c[0] == c[1])
    ok("差异 1e-12 < 1e-9 也同类（舍入）", c[0] == c[2])
    ok("可见差异（2.0 vs 4.0）不同类", c[0] != c[3])
    ok("class_id 长度 = 行数", c.size == F.shape[0])
    ok("class_id 是整数数组", np.issubdtype(c.dtype, np.integer))
    ok("class_id 要求二维 -> ValueError", raises(lambda: class_id(np.zeros(3))))

    # ------------------------------------------------------------- build_matrix
    print("\n[③ build_matrix：选列 + log 尺度 + 校验]")
    names = ["m", "kL_geo", "dist_center", "angle_center"]
    data = {"features": np.array([[8.0, 2.0, 3.0, 1.0],
                                  [16.0, 5.0, 7.0, 0.5]]),
            "names": names, "svd_rank": np.array([2, 4])}
    X, y = build_matrix(data, log_scale=True)
    ok("形状 (2,4)", X.shape == (2, 4))
    ok("y = svd_rank", np.array_equal(y, [2, 4]))
    ok("kL_geo 做了 log1p", np.allclose(X[:, 1], np.log1p([2.0, 5.0])))
    ok("dist_center 做了 log1p", np.allclose(X[:, 2], np.log1p([3.0, 7.0])))
    ok("非尺度量 m 保持原值", np.allclose(X[:, 0], [8.0, 16.0]))
    ok("angle_center 不在 SCALE_FEATURES 里保持原值", np.allclose(X[:, 3], [1.0, 0.5]))
    X2, _ = build_matrix(data, names=["kL_geo"], log_scale=False)
    ok("按名选列 + 不 log", np.allclose(X2[:, 0], [2.0, 5.0]))
    ok("未知特征名 -> ValueError", raises(lambda: build_matrix(data, names=["不存在"])))
    data_neg = {"features": np.array([[-1.0]]), "names": ["ka"], "svd_rank": np.array([2])}
    ok("尺度特征出现负值 -> ValueError", raises(lambda: build_matrix(data_neg, log_scale=True)))

    # --------------------------------------------------------- 相关性/方差
    print("\n[④ 相关性与方差分解：在已知数据上必须给出正确值]")
    x = np.arange(1.0, 11.0)
    ok("完美正相关 ρ=1", abs(pearson_spearman(x, 2 * x + 1)["pearson"] - 1.0) < 1e-12)
    ok("完美负相关 ρ=-1", abs(pearson_spearman(x, -x)["pearson"] + 1.0) < 1e-12)
    ok("Spearman 对单调变换不变",
       abs(pearson_spearman(x, np.exp(x))["spearman"] - 1.0) < 1e-12)
    ok("长度不符 -> ValueError", raises(lambda: pearson_spearman(x, x[:-1])))
    ok("长度 <2 -> ValueError", raises(lambda: pearson_spearman(np.array([1.0]), np.array([2.0]))))

    # 方差分解：组内常数、组间不同 -> R²=1
    yv = np.array([1.0, 1.0, 5.0, 5.0, 9.0, 9.0])
    gv = np.array([0, 0, 1, 1, 2, 2])
    ok("组内常数 -> R²_group = 1", abs(group_variance_ratio(yv, gv) - 1.0) < 1e-12)
    ok("全常数 -> R²_group = 0", group_variance_ratio(np.ones(5), np.zeros(5, dtype=int)) == 0.0)
    # 手算：y=[0,2], g=[0,0] -> 组内方差=2, 总方差=2 -> R²=0
    ok("单组 -> R²_group = 0", abs(group_variance_ratio(np.array([0.0, 2.0]),
                                                        np.array([0, 0]))) < 1e-12)
    ok("长度不符 -> ValueError", raises(lambda: group_variance_ratio(np.ones(3), np.array([0, 1]))))

    # ------------------------------------------------------------- 元检查
    print("\n[⑤ 元检查：'按行随机切'必须能被识别为泄漏]")
    key3 = np.repeat(np.arange(100), 4)
    perm = np.random.default_rng(0).permutation(key3.size)
    tr_r, te_r = perm[:300], perm[300:]
    leak_detected = len(set(int(k) for k in np.unique(key3[tr_r]))
                       & set(int(k) for k in np.unique(key3[te_r]))) > 0
    ok("按行随机切会产生 key 重叠（所以不能用）", leak_detected, kind="meta")
    tr_s, te_s = split_by_key(key3, seed=0)[0], split_by_key(key3, seed=0)[2]
    ok("按 key 切没有重叠", len(set(int(k) for k in np.unique(key3[tr_s]))
                                & set(int(k) for k in np.unique(key3[te_s]))) == 0, kind="meta")

    # 真实数据集抽查（存在才跑）
    p = ROOT / "results" / "exp05_labels_full.npz"
    if p.exists():
        d = load_dataset(p)
        ok("真实数据：行数与标签一致", d["features"].shape[0] == d["svd_rank"].size)
        ok("真实数据：特征名 15 个", len(d["names"]) == 15, f"{len(d['names'])}")
        ok("真实数据：group_id 是整数", np.issubdtype(d["group_id"].dtype, np.integer))
        ok("真实数据：independent 是 bool", d["independent"].dtype == bool)
        cls = class_id(d["features"])
        ok("真实数据：类数 < 独立块数（对称副本存在）",
           len(np.unique(cls)) < int(d["independent"].sum()),
           f"{len(np.unique(cls))} 类 / {int(d['independent'].sum())} 独立块")
        trn, van, ten = split_by_key(d["group_id"], seed=0)
        try:
            assert_no_group_leak(trn, van, ten, d["group_id"])
            clean = True
        except ValueError:
            clean = False
        ok("真实数据：按 group_id 切分无泄漏", clean)

    print("\n" + "=" * 78)
    total = sum(COUNTS.values())
    if failures:
        print(f"结果:FAIL({len(failures)} 项)-> {failures}")
        print(f"计数:{total} = {COUNTS['disc']} 有鉴别力 + {COUNTS['base']} 基线"
              f" + {COUNTS['meta']} 元测试")
        return 1
    print(f"结果:PASS —— {total} 项 = {COUNTS['disc']} 有鉴别力 + {COUNTS['base']} 基线"
          f" + {COUNTS['meta']} 元测试")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
