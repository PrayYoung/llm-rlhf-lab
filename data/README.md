# 数据说明

本仓库使用的所有公开数据均来自 Hugging Face Hub，并遵循各自的开源许可：

| 数据集 | 来源 | 许可 | 用途 |
| ------ | ---- | ---- | ---- |
| Anthropic/hh-rlhf | https://huggingface.co/datasets/Anthropic/hh-rlhf | OpenRAIL-like | 偏好数据、SFT 派生、PPO prompts |
| stanfordnlp/SHP | https://huggingface.co/datasets/stanfordnlp/SHP | CC BY-SA 4.0 | 偏好数据增强 |

转换脚本会将原始样本规整为统一结构：

```json
{
  "prompt": "System/User 拼接后的对话上下文（Assistant 留空）",
  "chosen": "助手优选回复",
  "rejected": "助手劣选回复"
}
```

附加导出：

- `*_pairwise.jsonl`：用于奖励模型训练。
- `*_sft.jsonl`：SFT 所需的 prompt→response 样本。
- `*_prompts.jsonl`：PPO 采样的 prompt 列表。

如需引入自定义数据，请保持相同字段，并更新许可说明。下载过程默认依赖 Hugging Face Token（若必要），可在 `.env` 中配置 `HF_TOKEN`。
