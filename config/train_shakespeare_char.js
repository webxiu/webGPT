/**
 * train_shakespeare_char.js —— 对应 nanoGPT 的 config/train_shakespeare_char.py
 *
 * 用法（和 Python 版一模一样，只是把 python 换成 node）：
 *   node train.js config/train_shakespeare_char.js --device=cpu --compile=False \
 *     --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 \
 *     --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 \
 *     --lr_decay_iters=2000 --dropout=0.0
 */
export default {
  out_dir: 'output/shakespeare_char',
  eval_interval: 250, // 这个数据集很小，容易过拟合，所以评估勤一点
  eval_iters: 200,
  log_interval: 10,

  always_save_checkpoint: false, // 只在 val loss 变好时保存

  dataset: 'shakespeare_char',
  gradient_accumulation_steps: 1,
  batch_size: 64,
  block_size: 256, // 最多回看 256 个字符

  // 迷你 GPT :)
  n_layer: 6,
  n_head: 6,
  n_embd: 384,
  dropout: 0.2,

  learning_rate: 1e-3,
  max_iters: 5000,
  lr_decay_iters: 5000,
  min_lr: 1e-4, // 通常是 learning_rate / 10
  beta2: 0.99, // 每轮 token 数少，β2 可以调大一点

  warmup_iters: 100,
};
