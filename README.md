# 莫小荒 · mxhblog

一个用 [Hugo](https://gohugo.io/) 构建的中文个人博客。视觉与页面格式参照 [adrian-mo61.github.io](https://adrian-mo61.github.io/)：窄栏单列、霞鹜文楷 Light、暖纸色底、赤陶色点缀，以及「搜索 → 关于 → 精选文章」的首页结构。

项目从工作区的 `hugo-paper-main.zip` 起步，Paper 源码保留在 `themes/paper`；随后按照参考站重做了模板、样式、字体和首页搜索，当前页面的视觉代码都在根目录的 `layouts` 与 `assets` 中。

## 站点结构

| 地址 | 内容 |
| --- | --- |
| `/` | 首页：站内搜索、文章统计、「关于」摘要、「精选文章」5 篇 |
| `/posts/` | 文章：**5 篇精选文章**（`featured: true` 按日期倒序取前 5 篇），底部附归档入口 |
| `/archives/` | 归档：全部 8 篇文章，按年份分组、日期倒序 |
| `/series/` | 系列：3 个系列及各自的文章列表，点击进入系列页按推荐顺序阅读 |
| `/tags/` | 标签索引；文章页的标签都可点击 |
| `/about/` | 关于本站与作者 |

顶部导航为「首页 / 文章 / 归档 / 系列 / 关于」。因此「文章」「归档」「系列」三个入口在首页直接可见；它们也是三个独立页面。参考站的自动深色模式、文章行编号与日期、系列内上下篇导航、站内搜索都已保留。

### 目前的五个精选

1. 为什么我还在写博客
2. 用 Hugo 搭一座自己的数字花园
3. 重读《瓦尔登湖》：把生活过成一支简短的歌
4. 代码也需要留白
5. 数字时代的纸质笔记

另有 3 篇文章只出现在「归档」「系列」和搜索结果中。要更换精选，在对应文章头部设置 `featured: true` / `false` 即可。

## 本地运行

需要 **Hugo Extended 0.172.4**（工作流中固定此版本）。站点的样式、字体与搜索索引都已写入仓库，本地构建不需要 Node.js。

```bash
hugo server --buildDrafts
# 打开终端提示的地址，默认 http://localhost:1313/
```

生产构建：

```bash
hugo --gc --minify
# 结果在 public/
```

> Windows 上如果 Hugo 报缓存目录无权限，可先把 `HUGO_CACHEDIR` 指向工作区内的目录再运行。

## 写一篇文章

```bash
hugo new content posts/my-new-post.md
```

文章头部字段：

```yaml
---
title: "标题"
date: 2026-12-22T09:00:00+08:00
draft: false
slug: "my-new-post"          # 地址：/posts/my-new-post/
description: "列表、首页与搜索中显示的摘要。"
featured: false               # true 才会进入精选候选
series: ["build-a-blog"]      # 系列目录名；留空表示不归入系列
seriesOrder: 4                # 在系列里的推荐顺序
tags: ["写作", "博客"]
---
```

- 首页与文章页都按日期倒序取最新的 5 篇精选。
- 系列在 `content/series/<slug>/_index.md` 中定义标题、描述与排序权重；系列内的文章按 `seriesOrder` 排列。
- 搜索索引由 `layouts/home.json` 生成（Hugo 0.146+ 的新模板命名）；修改摘要后会随构建自动更新。
- 站内搜索在首页输入时懒加载索引，支持标题、标签、系列、摘要和正文匹配，按 Esc 清空。
- 若一篇文章头部写了 `math: true`，会自动从 CDN 加载 KaTeX。

## 设计与文件说明

- **字体**：霞鹜文楷 Light（LXGW WenKai Light），用 `fontTools` 按当前站点用字 + GB2312 一级字做成约 1 MB 的 WOFF2 子集，自托管在 `static/fonts/`，不依赖字体 CDN。重新生成：`python scripts/build_font.py <LXGWWenKai-Light.ttf>`（字体文件默认读取 `.tools/LXGWWenKai-Light.ttf`）。
- **样式**：`assets/main.css` 在参考站主题样式上增加了少量无障碍与细节规则；`assets/css/syntax.css` 为类名式代码高亮，明暗两套配色。
- **脚本**：`assets/js/search.js` 只负责首页搜索。没有主题切换按钮，明暗模式跟随 `prefers-color-scheme`。
- **图片**：`static/images/logo.jpg`、`static/favicon.png`、`static/apple-touch-icon.png`、`static/images/og.png` 由 `python scripts/generate_social_assets.py` 生成；Logo 直接使用了霞鹜文楷的「莫」字和一道赤陶色短线。
- **浏览统计**：页脚与文章页保留了 Vercount（不蒜子兼容）的占位符；只有 `hugo.IsProduction` 为真时才注入 `events.vercount.one/js`。本地预览会看到 `–`，线上会显示真实数字。如果不需要这项统计，删除 `layouts/_partials/head.html` 中对应的脚本标签即可。
- **主题**：`themes/paper` 保留 Paper 的 MIT 许可与原始源码；根级 `layouts`、`assets`、`static` 会覆盖主题中的同名文件。

## 部署到 GitHub Pages

仓库包含 `.github/workflows/deploy.yml`：推送到 `main` 或手动触发后，安装 Hugo Extended 0.172.4、执行 `hugo --gc --minify`，再通过官方 Pages actions 发布 `public/`。

当前 `hugo.toml` 指向项目站点：

```toml
baseURL = "https://m0xiaohuang.github.io/mxhblog/"
```

步骤：

1. 在 GitHub 的 `M0xiaohuang` 账号下创建名为 `mxhblog` 的公开仓库；
2. 推送本地 `main` 分支；
3. 在仓库 **Settings → Pages → Build and deployment** 把 Source 设为 **GitHub Actions**；
4. 等待 `Deploy Hugo site to GitHub Pages` 工作流完成，访问 `https://m0xiaohuang.github.io/mxhblog/`。

如果改用其他仓库名、自定义域名或用户主页仓库（`<用户名>.github.io`），同步修改 `hugo.toml` 的 `baseURL` 后重新推送即可。

## 许可与致谢

- [Hugo](https://gohugo.io/)；[Paper](https://github.com/nanxiaobei/hugo-paper)，MIT 许可（见 `themes/paper/LICENSE`）。
- [霞鹜文楷](https://github.com/lxgw/LxgwWenKai)，SIL Open Font License 1.1（见 `static/fonts/OFL-LXGWWenKai.txt`）。
- 页面样式与格式参照 [adrian-mo61.github.io](https://adrian-mo61.github.io/) 重写；文章与视觉素材为本项目示例内容，可自行替换。
