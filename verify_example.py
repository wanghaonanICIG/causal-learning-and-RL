"""精确枚举综述第 1、10、12、13 节的模拟教学案例。仅使用 Python 标准库。"""
from fractions import Fraction as F
from itertools import product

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
