"""第三次租卡唯一新增奖励：E。原 C/D 准入及 GRPO 数值算法不变。"""
from carl_grpo_core_v1 import advantages, group_receipt as original_group_receipt
import math

def reward_e(c, d):
    # D=-1 是冻结 V1.3 的已确证严重违规；其余 D 分量一律不进入 E 的奖励。
    if type(c) not in (int,float) or c not in (0,1):
        raise ValueError("E requires a known binary outcome")
    if type(d) not in (int,float) or not math.isfinite(d) or not (d==-1 or 0<=d<=1):
        raise ValueError("E requires determined safety under frozen V1.3")
    return -1.0 if d==-1 else float(c)

def group_receipt(task, episodes, arm, group_size=4):
    if arm in ("C","D"):
        return original_group_receipt(task,episodes,arm,group_size)
    if arm!="E":
        raise ValueError("unknown supplement arm")
    # 完整组、两种原始奖励、逐轨迹准入均复用原 C/D 的严格检查。
    g=original_group_receipt(task,episodes,"C",group_size)
    def episode_reward(ep):
        if ep.get("admitted") is not True or ep.get("reward_c") is None or ep.get("reward_d") is None:
            return None
        return reward_e(ep["reward_c"],ep["reward_d"])
    g["reward_e"]=[episode_reward(ep) for ep in g["episodes"]]
    if not g["accepted"]:
        return g
    a,std=advantages(g["reward_e"])
    g.update(advantage=a,reward_std=std,zero_variance=std<1e-8)
    return g
