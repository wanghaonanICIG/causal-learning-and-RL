"""精确枚举两轮教学策略，并复核进阶篇的数值示例。仅使用 Python 标准库。"""
from fractions import Fraction as F
from itertools import product
from math import log, sqrt

# 1 表示上基础课、仍有困难、补课。0 分别表示常规课、已经熟练、练习。
difficulty = {0: F(8, 10), 1: F(5, 10)}
tutoring = {0: F(2, 10), 1: F(8, 10)}
success = {(0, 0): F(9, 10), (0, 1): F(8, 10),
           (1, 0): F(2, 10), (1, 1): F(6, 10)}


def prob(p, outcome):
    return p if outcome else 1 - p


def logged_trajectories():
    for first, state, action, passed in product((0, 1), repeat=4):
        behavior = F(1, 2) * prob(tutoring[state], action)
        mass = (behavior * prob(difficulty[first], state)
                * prob(success[state, action], passed))
        yield first, state, action, passed, mass, behavior


def observed_rate(action):
    rows = [(y, mass) for first, _, a, y, mass, _ in logged_trajectories()
            if first == 1 and a == action]
    return sum(y * mass for y, mass in rows) / sum(mass for y, mass in rows)


def value(first, policy):
    return sum(prob(difficulty[first], l) * success[l, policy[l]] for l in (0, 1))


def importance_sampling(first, policy):
    return sum(mass * y / behavior
               for a0, state, a1, y, mass, behavior in logged_trajectories()
               if first == a0 and policy[state] == a1)


def sequential_corrections():
    """第 28 节。按真实行为概率逐条计算两步残差，保留第二步不匹配的首轮数据。"""
    initial = F(60, 100)
    predicted = {0: F(80, 100), 1: F(50, 100)}
    first_step = last_step = F(0)
    for a0, state, a1, y, mass, behavior in logged_trajectories():
        if a0 == 1:
            first_step += mass * 2 * (predicted[state] - initial)
            if a1 == state:
                last_step += mass * (y - predicted[state]) / behavior
    assert initial + first_step + last_step == value(1, (0, 1))
    return first_step, last_step


def check_designs():
    # 第 17–20 节。分配效应、校际趋势、门槛跳跃与中介标准化。
    assert F(66 - 62, 60 - 40) == F(1, 5)
    assert (64 - 62, 64 + 10 - 62) == (2, 12)
    assert (68 - 50) - (66 - 60) == 12
    assert F(68 - 62, 80 - 20) == F(1, 10)
    mixed = F(60 * 56 + 40 * 76, 100)
    total = F(30 * 56 + 70 * 76, 100)
    assert (mixed - 55, total - mixed) == (9, 6)

    # 第 22 节。每组 50 人，改变熟练者补课率。
    for rate, expected in [(80, 80), (20, 32), (2, 3.9)]:
        weights = [F(5, 4)] * 40 + [F(100, rate)] * (rate // 2)
        ess = sum(weights)**2 / sum(w*w for w in weights)
        assert round(float(ess), 1) == expected
    cells = [(0.6, 40), (0.2, 10), (0.8, 10), (0.9, 40)]
    se = sqrt(sum(p * (1-p) / n for p, n in cells)) / 2
    assert [round(15 + sign * 196 * se, 1) for sign in (-1, 1)] == [-4.7, 34.7]


def check_decisions():
    # 第 25 节。逐一枚举真实状态和预警，核算有噪声的分配规则。
    alert = {0: F(1, 10), 1: F(8, 10)}
    passed = sum(F(1, 2) * prob(alert[s], a) * success[s, a]
                 for s, a in product((0, 1), repeat=2))
    assert passed == F(141, 200)
    assert [round(60 + 30*r**4, 1) for r in (0.9, 0.8)] == [79.7, 72.3]
    assert [30 + F(60*m, 100) for m in (20, 60, 40, 70)] == [42, 66, 54, 72]
    assert sequential_corrections() == (F(5, 100), F(10, 100))

    # 第 29、31、32 节。迁移、单侧置信下界和两天点击数。
    moved = [sum(prob(F(1, 10), s) * success[s, policy[s]] for s in (0, 1))
             for policy in ((1, 1), (0, 0), (0, 1))]
    assert moved == [F(x, 100) for x in (78, 83, 87)]
    lower = [5 - 125 * sqrt(log(20)/(2*n)) for n in (100, 1000)]
    assert (round(lower[0], 1), round(lower[1], 2)) == (-10.3, 0.16)
    clicks = [day1 + F(retained * 60, 100) for day1, retained in ((40, 80), (55, 40))]
    assert clicks == [88, 79] and F(55 - 40, 48 - 24) == F(5, 8)


if __name__ == "__main__":
    assert sum(row[4] for row in logged_trajectories()) == 1
    assert (observed_rate(1), observed_rate(0)) == (F(64, 100), F(76, 100))
    assert value(1, (1, 1)) - value(1, (0, 0)) == F(15, 100)
    historical = sum(y * mass for a0, _, _, y, mass, _ in logged_trajectories()
                     if a0 == 1) / F(1, 2)
    assert historical == F(70, 100)
    print("第一轮  熟练时  困难时   策略价值")
    values = {}
    for first in (0, 1):
        for policy in product((0, 1), repeat=2):
            v = value(first, policy)
            assert v == importance_sampling(first, policy)
            values[first, policy] = v
            print(f"  {first}       {policy[0]}       {policy[1]}      {float(v):.0%}")
    assert values[0, (0, 1)] == F(66, 100)
    assert max(values.values()) == F(75, 100)
    assert [key for key, v in values.items() if v == max(values.values())] == [(1, (0, 1))]
    print("8 种策略的 g 公式与重要性采样结果完全相同。")
    check_designs()
    check_decisions()
    print("进阶算例通过。序贯双重稳健的两步修正分别为 +5 和 +10 个百分点。")
