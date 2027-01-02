# 莫小荒的 AI Lab

一个用 [Hugo](https://gohugo.io/) 构建的中文 LLM 技术知识博客，线上地址是 [m0xiaohuang.github.io](https://m0xiaohuang.github.io/)。

界面使用 [PaperModX](https://github.com/reorx/hugo-PaperModX) 主题，在保留原有极简风格的基础上，补充了知识体系首页、八个技术专题页、分类/标签/系列导航、文章目录、相关文章与同专题上下篇导航。

## 内容结构

站点围绕大语言模型整理为八个专题：

1. **LLM Fundamentals**：语言模型、自回归、Softmax、交叉熵、反向传播与张量运算。
2. **Tokenization & Embedding**：Tokenizer、BPE/BBPE、WordPiece/Unigram、SentencePiece 与 Embedding。
3. **Transformer Architecture**：整体架构、位置编码与 RoPE、Self-Attention、MQA/GQA、FFN、归一化、残差与输出层。
4. **LLM Training**：预训练数据与目标、Batch 与梯度累积、AdamW、混合精度、分布式并行与 Scaling Laws。
5. **Post-training**：SFT、Chat Template、RLHF/PPO、DPO、GRPO、LoRA/QLoRA。
6. **Inference & Deployment**：Prefill/Decode、KV Cache、采样、量化、FlashAttention、PagedAttention/vLLM 与端侧部署。
7. **Advanced Topics**：长上下文、高效注意力、MoE、知识蒸馏、多模态、RAG、Agent、递归模型与推理时计算。
8. **Deep Learning & Engineering**：PyTorch/Autograd、神经网络基础、GPU/CUDA 与性能建模。

> 具体写作与发布步骤请看 [更新博客.md](更新博客.md)。

## 页面结构

| 地址 | 内容 |
| --- | --- |
| `/` | 首页：个人简介与站点定位、知识体系入口、最新文章、专题与系列入口 |
| `/topics/` | 知识体系总览：八个专题卡片与阅读建议 |
| `/topics/<slug>/` | 专题页：专题介绍、知识目录、按阅读顺序排列的文章列表、相关专题 |
| `/posts/` | 全部文章：按时间倒序分页 |
| `/categories/` | 分类：按八个专题聚合文章 |
| `/tags/` | 标签：按技术标签聚合文章 |
| `/series/` | 系列：由文章的 `series` 字段自动汇总 |
| `/archives/` | 归档：按年份和月份列出全部文章 |
| `/about/` | 关于本站与作者 |
| `/index.xml` | 全站 RSS |

顶部导航为「知识体系 / 文章 / 分类 / 标签 / 系列 / 归档 / 关于」，站点标题「莫小荒的 AI Lab」链接回首页。文章页提供目录（宽屏时固定在右侧）、面包屑、分类/系列/标签导航、同专题上一篇/下一篇与相关文章。默认跟随系统明暗模式，标题右侧可手动切换。

## 主题与自定义

主题源码以文件形式保存在 `themes/PaperModX`（PaperModX 提交 `6f9714c`，MIT 许可），不需要额外克隆子模块。根目录下的覆盖与扩展文件包括：

- `layouts/index.html`：自定义首页。
- `layouts/topics/list.html`：知识体系总览与专题落地页。
- `layouts/_default/single.html`、`list.html`、`terms.html`：文章页、列表页与分类法页。
- `layouts/partials/`：面包屑、文章元信息、相关文章、同专题上下篇、文章卡片与专题卡片等。
- `layouts/partials/extend_head.html`：默认社交分享图与 MathJax 3 配置。
- `layouts/_default/rss.xml`：站点 RSS 模板。
- `assets/css/extended/custom.css`：站点设计系统、版式、卡片、专题页、文章排版与响应式样式。
- `assets/css/extended/highlight.css`：预先编译好的代码高亮配色。
- `static/js/mathjax/`：自托管的 MathJax 3（`tex-mml-chtml.js` 与 CHTML 字体），避免依赖外部 CDN，离线或受限网络下也能渲染公式。

为了在 Hugo 0.172.4 上构建，主题里做了几处兼容修补：用 `resources.GetRemote` 代替已移除的 `getJSON`；用 `hugo.Data` 代替已移除的 `.Site.Data`；去掉 Sass 管线改读 CSS；修正中文标题的侧边目录滚动高亮；把已弃用的 `.Language.LanguageDirection`、`.Language.LanguageCode` 分别改为 `.Language.Direction`、`.Language.Locale`。

`hugo.toml` 启用了 `categories`、`tags`、`series` 三个分类法。数学公式使用 Goldmark passthrough 保留 `\[ ... \]` 与 `\( ... \)`，再由本地托管的 MathJax 3 在浏览器中渲染；单篇文章可通过 `math: false` 关闭。行间公式内如果出现以 `+ ` 开头的行或单独的 `=` 行，会被 Markdown 误认为列表或标题下划线，应把运算符放在上一行末尾或避免行首单独出现。

## 本地运行

需要 **Hugo Extended 0.172.4**（与 GitHub Actions 中一致）。本地构建不需要 Node.js。

```powershell
# 在工作区根目录，打开 http://127.0.0.1:1313/
.\.tools\hugo\hugo.exe server --bind 127.0.0.1 --port 1313 --baseURL http://127.0.0.1:1313/ --buildDrafts
```

如果本机没有 `.tools` 中的 Hugo，可将命令开头的路径换成已安装的 `hugo`：

```bash
hugo server -D
```

生产构建：

```bash
hugo --gc --minify
# 结果在 public/
```

如果 Windows 上 Hugo 报缓存目录无权限，可把 `HUGO_CACHEDIR` 指向工作区内的目录。

## 写文章

文章放在 `content/posts/`，文件名决定地址：

```markdown
---
title: "文章标题"
date: 2027-01-02T10:00:00+08:00
lastmod: 2027-01-02T10:00:00+08:00
description: "一句话摘要，显示在列表与 SEO 中。"
summary: "一两句话的摘要。"
categories: ["LLM Fundamentals"]
tags: ["LLM", "Transformer"]
series: ["LLM 入门"]
weight: 20
ShowToc: true
math: true
---

正文从这里开始。行内公式写作 \(x\)，行间公式写作 \[ ... \]。
```

- `categories` 用于把文章归入八个专题之一，取值应与 `content/topics/` 下的 `topic` 字段一致。
- `tags` 是自由技术标签；`series` 用于组织连续阅读的系列。
- 同一 `categories` 内的文章按 `weight` 从小到大排序，专题页和文章底部的上一篇/下一篇都使用这个顺序。
- 设置 `draft: true` 的文章不会发布；`date` 不要写未来时间。
- 新增专题时，需要在 `content/topics/<slug>/_index.md` 中填写 `title`、`description`、`topic`、`order` 与专题正文，并在该文件的知识目录中列出文章链接。

更完整的步骤见 [更新博客.md](更新博客.md)。

## 图标与图片

- `static/favicon.ico`、`favicon-16x16.png`、`favicon-32x32.png`、`apple-touch-icon.png` 是站点图标。
- `static/images/og.png` 是 1200×630 的分享图。
- `static/images/logo.jpg` 用于首页头像。
- 这些图片可以用 `python scripts/generate_social_assets.py <LXGWWenKai-Light.ttf>` 重新生成。
- 页面不加载霞鹜文楷字体文件，字体只用于生成「莫」字品牌的图标和分享图；其 OFL 许可保留在 `static/fonts/OFL-LXGWWenKai.txt`。

## 部署到 GitHub Pages

仓库是用户主页仓库 `M0xiaohuang/M0xiaohuang.github.io`，`hugo.toml` 指向根域名：

```toml
baseURL = "https://m0xiaohuang.github.io/"
```

`.github/workflows/deploy.yml` 在每次推送到 `main` 或手动触发时安装 Hugo Extended 0.172.4、运行 `hugo --gc --minify`，再通过官方 Pages actions 发布 `public/`。Pages 的 Source 已设为 **GitHub Actions**。

如果以后改成其他仓库名或自定义域名，需要同步修改 `hugo.toml` 的 `baseURL`，并在仓库的 **Settings → Pages** 中相应调整。

## 许可与致谢

- [Hugo](https://gohugo.io/)；[PaperModX](https://github.com/reorx/hugo-PaperModX)，MIT 许可（见 `themes/PaperModX/LICENSE`）。
- 视觉与结构参考 [elderlyaugustus 的博客](https://elderlyaugustus.github.io/)。
- [霞鹜文楷](https://github.com/lxgw/LxgwWenKai)，SIL Open Font License 1.1（见 `static/fonts/OFL-LXGWWenKai.txt`）；当前只用于生成图标和分享图。
