# 莫小荒

一个用 [Hugo](https://gohugo.io/) 构建的中文个人博客，线上地址是 [m0xiaohuang.github.io](https://m0xiaohuang.github.io/)。视觉与页面格式参照 [adrian-mo61.github.io](https://adrian-mo61.github.io/)：窄栏单列、霞鹜文楷 Light、暖纸色底、赤陶色点缀，以及「搜索 → 关于 → 精选文章」的首页结构。

项目从工作区的 `hugo-paper-main.zip` 起步，Paper 源码保留在 `themes/paper`，页面模板、样式和脚本都在根目录的 `layouts`、`assets` 中。

## 当前状态

**示例文章已经全部删除，站点现在是空的。** 第一篇属于你自己的文章发布后，首页、文章页、归档、搜索和 GitHub Pages 都会自动更新。

> 具体操作请直接看 [更新博客.md](更新博客.md)。下面保留的是项目结构和开发说明。

## 站点结构

| 地址 | 内容 |
| --- | --- |
| `/` | 首页：站内搜索、文章统计、「关于」摘要、「精选文章」列表 |
| `/posts/` | 文章：最多显示 5 篇，优先 `featured: true`，篇数不够时用最近的文章补齐 |
| `/archives/` | 归档：全部文章，按年份分组、日期倒序 |
| `/series/` | 系列：由文章的 `series` 字段自动生成 |
| `/tags/` | 标签：由文章标签自动生成 |
| `/about/` | 关于本站与作者 |

顶部导航为「首页 / 文章 / 归档 / 系列 / 关于」。首页和文章页最多展示 5 篇文章；归档始终包含全部文章。站内搜索覆盖标题、标签、系列、摘要和正文，自动暗色模式随系统设置切换。

## 怎么更新博客

最省事的方式是直接在 GitHub 网页上新建或修改 Markdown 文件，详细步骤、文章模板和常见问题都在 [更新博客.md](更新博客.md)。

如果在本地写作：

```powershell
# 在工作区根目录预览，打开 http://127.0.0.1:1313/
.\.tools\hugo\hugo.exe server --bind 127.0.0.1 --port 1313 --baseURL http://127.0.0.1:1313/ --buildDrafts
```

文章文件放在 `content/posts/` 下，文件名决定地址，例如 `my-first-post.md` 对应 `/posts/my-first-post/`。每篇文章头部的基本字段：

```yaml
---
title: "标题"
date: 2026-12-22T09:00:00+08:00
description: "列表、首页与搜索中显示的摘要。"
featured: false
tags: ["随记"]
---
```

- 不写 `draft: true` 才会被生产站点收录；`date` 也不能是未来时间，否则 Hugo 默认不会发布。
- 不想加系列时可以完全不写 `series` 和 `seriesOrder`；想归入系列时写 `series: ["系列名"]` 和 `seriesOrder: 1`。
- 首页和文章页取「最多 5 篇」：`featured: true` 优先，数量不足时补入最近的文章；归档不受此限制。
- 搜索索引由 `layouts/home.json` 在构建时自动生成，不需要手动维护。
- 文章头部写 `math: true` 时会自动加载 KaTeX。

如果本地构建报 Hugo 缓存目录无权限，可以把 `HUGO_CACHEDIR` 指向工作区内的目录。

## 设计与文件说明

- **字体**：霞鹜文楷 Light（LXGW WenKai Light），用 `fontTools` 按站点用字 + GB2312 一级字做成约 1 MB 的 WOFF2 子集，自托管在 `static/fonts/`。重新生成：`python scripts/build_font.py <LXGWWenKai-Light.ttf>`（默认读取 `.tools/LXGWWenKai-Light.ttf`）。
- **样式**：`assets/main.css` 在参考站主题样式上增加了少量无障碍与细节规则；`assets/css/syntax.css` 为类名式代码高亮，明暗两套配色。
- **脚本**：`assets/js/search.js` 只负责首页搜索；明暗模式跟随 `prefers-color-scheme`。
- **图片**：`static/images/logo.jpg`、`static/favicon.png`、`static/apple-touch-icon.png`、`static/images/og.png` 由 `python scripts/generate_social_assets.py` 生成。
- **浏览统计**：只有 `hugo.IsProduction` 为真时才注入 `events.vercount.one/js`；本地预览显示 `–`。不需要可在 `layouts/_partials/head.html` 中删除对应脚本。
- **主题**：`themes/paper` 保留 Paper 的 MIT 许可与原始源码；根级 `layouts`、`assets`、`static` 会覆盖主题中的同名文件。

## 部署到 GitHub Pages

仓库是用户主页仓库 `M0xiaohuang/M0xiaohuang.github.io`，`hugo.toml` 指向根域名：

```toml
baseURL = "https://m0xiaohuang.github.io/"
```

仓库包含 `.github/workflows/deploy.yml`：每次推送到 `main`（或手动触发）时安装 Hugo Extended 0.172.4、运行 `hugo --gc --minify`，再通过官方 Pages actions 发布 `public/`。Pages 的 Source 已设为 **GitHub Actions**。

如果以后改成其他仓库名或自定义域名，需要同步修改 `hugo.toml` 的 `baseURL`，并在仓库的 **Settings → Pages** 中相应调整。

## 许可与致谢

- [Hugo](https://gohugo.io/)；[Paper](https://github.com/nanxiaobei/hugo-paper)，MIT 许可（见 `themes/paper/LICENSE`）。
- [霞鹜文楷](https://github.com/lxgw/LxgwWenKai)，SIL Open Font License 1.1（见 `static/fonts/OFL-LXGWWenKai.txt`）。
- 页面样式与格式参照 [adrian-mo61.github.io](https://adrian-mo61.github.io/) 重写。
