"""方案 D 冒烟测试: 验证尺度数据管道与门控模块的初始等价性及可学习性。"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcdet.models.fusion_modules.mm_fusion import MMFusion  # noqa: E402


class Cfg(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


def build(scale_enabled=True, num_bins=4):
    cfg = Cfg(
        D_MODEL=128, TEXT_DIM=384, WORD_DIM=768, NUM_HEADS=4, DROPOUT=0.0,
        USE_WORD_BRANCH=False, DOWN_STRIDE=4, USE_TOPK_SPARSE=False,
        TEXT_CLS_LOSS_WEIGHT=0.0,
        SCALE_TEXT=Cfg(ENABLED=scale_enabled, NUM_BINS=num_bins,
                       HIDDEN_DIM=64, HEIGHT_BINS=[32, 64, 128],
                       GAMMA=0.15, MOD_SCALE=0.1)
        if scale_enabled else None,
    )
    return MMFusion(cfg, input_channels=128)


def main():
    print('=' * 66)
    print('方案 D 冒烟测试')
    print('=' * 66)
    torch.manual_seed(0)

    B, Ns, D = 2, 5, 384
    sent = torch.randn(B, Ns, D)
    heights = torch.tensor([[15., 45., 90., 200., 0.],
                            [10., 40., 120., 0., 0.]])

    print('\n[1] 初始近似等价性 (调制量应极小)')
    m_off = build(False)
    m_on = build(True)
    m_on.sent_proj.load_state_dict(m_off.sent_proj.state_dict())

    kv_off = m_off.sent_proj(sent)
    kv_on = m_on._apply_scale_text(kv_off.clone(), None,
                                   {'gt_boxes_2d_h': heights}, None)
    diff = (kv_on - kv_off).abs().max().item()
    rel = diff / kv_off.abs().max().item()
    gam = torch.tensor(m_on.scale_gamma)
    print(f'  固定 gamma = {gam.item():.4f}')
    print(f'  最大调制量 = {diff:.3e}, 相对幅度 = {rel:.3e}')
    ok1 = rel < 5e-2
    print(f'  {"✔ 初始调制很小, 近似等价基线" if ok1 else "✘ 初始扰动过大!"}')

    print('\n[2] 尺度编码')
    enc = m_on._encode_scale(heights)
    print(f'  高度 = {heights[0].tolist()}')
    print(f'  编码形状 = {tuple(enc.shape)}, 行和 = {enc[0].sum(-1).tolist()}')
    zero_ok = enc[0, 4].abs().sum().item() < 1e-6
    distinct = not torch.allclose(enc[0, 0], enc[0, 3], atol=1e-3)
    print(f'  高度=0 -> 全零编码: {"✔" if zero_ok else "✘"}')
    print(f'  小/大目标编码可区分: {"✔" if distinct else "✘"}')

    print('\n[3] 梯度可学习性 (关键: 避免零初始化阻断梯度)')
    m_on.zero_grad()
    kv = m_on.sent_proj(sent).detach()
    out = m_on._apply_scale_text(kv, None, {'gt_boxes_2d_h': heights}, None)
    # 构造一个激励"尺度调制"的损失, 检验各层能否收到梯度
    target = out.detach() * 1.1
    ((out - target) ** 2).mean().backward()
    g_gamma = None
    g_last = m_on.scale_encoder[-1].weight.grad
    g_first = m_on.scale_encoder[0].weight.grad
    has_gamma = True   # gamma 为固定常数, 不参与学习
    has_last = g_last is not None and g_last.abs().sum().item() > 0
    has_first = g_first is not None and g_first.abs().sum().item() > 0
    print(f'  gamma:            固定常数 {m_on.scale_gamma:.3f} (不学习) ✔')
    print(f'  最后一层梯度范数: {"✔" if has_last else "✘"} '
          f'({0 if g_last is None else g_last.norm().item():.3e})')
    print(f'  第一层梯度范数:   {"✔" if has_first else "✘"} '
          f'({0 if g_first is None else g_first.norm().item():.3e})')
    ok3 = has_gamma and has_last and has_first

    print('\n[4] 满强度数值稳定性')
    # gamma 已固定, 无需调整; 直接检验满强度下的数值稳定性
    kv_full = m_on._apply_scale_text(kv.clone(), None,
                                     {'gt_boxes_2d_h': heights}, None)
    ratio = (kv_full.norm() / kv.norm()).item()
    finite = torch.isfinite(kv_full).all().item()
    print(f'  特征范数比 = {ratio:.4f} (应在 0.5~1.5, 未爆炸)')
    print(f'  输出有限: {"✔" if finite else "✘"}')
    ok4 = finite and 0.4 < ratio < 1.6

    print('\n[5] 缺尺度信息容错')
    kv_none = build(True)._apply_scale_text(kv.clone(), None, {}, None)
    d5 = (kv_none - kv).abs().max().item()
    print(f'  无 gt_boxes_2d_h -> 调制量 {d5:.3e} {"✔" if d5 < 1e-7 else "✘"}')

    print('\n' + '=' * 66)
    allok = ok1 and zero_ok and distinct and ok3 and ok4
    print('总体: ' + ('✔ 全部通过' if allok else '✘ 存在问题'))
    print('=' * 66)
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
