# 墨下集 · mxhblog

一个用 [Hugo](https://gohugo.io/) 构建、以 [Paper](https://github.com/nanxiaobei/hugo-paper) 主题为起点的静态个人博客。纸色、墨色与一点朱红，配合自托管的中文衬线字体；没有数据库，没有跟踪脚本，构建结果直接部署到 GitHub Pages。

基于工作区中的 `hugo-paper-main.zip` 实现。主题源码放在 `themes/paper`，站点的版式、样式与脚本在项目根目录的 `layouts`、`assets` 中定制。

## 站点结构

| 地址 | 内容 |
| --- | --- |
| `/` | 首页：一张卷首语海报 + 「文章」「归档」「系列」三个入口 |
| `/posts/` | 文章：按日期排列的 **5 篇精选文章**（只取 `featured: true` 的前 5 篇） |
| `/archives/` | 归档：全部 8 篇文章，按年份、时间倒序 |
| `/series/` | 系列：3 个系列的导读，进入后按推荐顺序阅读 |
| `/tags/` | 标签索引，文章页的标签均可点击 |
| `/about/` | 关于本站与作者 |

### 目前的五个精选

1. 为什么我还在写博客
2. 用 Hugo 搭一座自己的数字花园
3. 重读《瓦尔登湖》：把生活过成一支简短的歌
4. 代码也需要留白
5. 数字时代的纸质笔记

另有 3 篇文章只出现在「归档」中。想更换精选，在对应文章头部设置 `featured: true` / `false` 即可；`layouts/posts/section.html` 会按日期取最新的 5 篇精选，并在页面下方提示还有多少篇未入选。

## 本地运行

需要 **Hugo Extended 0.172.4 或更新版本**（当前以 0.172.4 构建验证）。主题的样式已经在仓库中定制完成，本地构建不需要 Node.js。

```bash
hugo server --buildDrafts
# 打开终端里提示的地址，默认 http://localhost:1313/
```

也可以直接构建生产文件：

```bash
hugo --gc --minify
# 结果在 public/
```

> Windows 上如果 Hugo 报缓存目录无权限，可先设置 `HUGO_CACHEDIR` 到工作区内的目录，再运行命令。

## 写一篇文章

```bash
hugo new content posts/my-new-post.md
```

文章头部的可用字段：

```yaml
---
title: "标题"
date: 2026-12-22T09:00:00+08:00
draft: false
slug: "my-new-post"          # 文章地址：/posts/my-new-post/
summary: "列表与分享卡片中显示的摘要。"
featured: false               # true 才会进入「文章」页的精选候选
cover: "写"                   # 封面的大字，建议一个字
tone: "red"                   # 配色：red / olive / ochre / ink
series: ["build-a-blog"]      # 系列目录名，留空表示不归入系列
seriesOrder: 4                # 在系列里的推荐阅读顺序
tags: ["写作", "博客"]
---
```

- 系列是 Hugo 的 taxonomy，每个系列在 `content/series/<slug>/_index.md` 中定义标题、描述、符号和配色。
- 文章的阅读顺序由 `date` 决定；系列内的阅读顺序由 `seriesOrder` 决定。
- 正文里的 `##`、`###` 标题会自动生成目录；桌面端显示在左侧，窄屏时折叠在正文上方。
- 文中的代码块会自动附带「复制」按钮。

## 设计与实现

- **字体**：按当前站点用字 + GB2312 一级字生成的 Noto Serif SC 可变字体子集（约 1.4 MB），以 `font-display: swap` 自托管，避免依赖第三方 CDN。重新生成：`python scripts/build_font.py <NotoSerifSC-VF.ttf>`。
- **样式**：`assets/custom.css`，包含一套精简 reset 与全部页面视觉；使用 CSS 变量支持明暗两套纸墨配色。没有引入运行时 CSS 框架。
- **脚本**：`assets/js/site.js`，负责明暗主题记忆、移动端菜单、阅读进度、目录定位、代码复制和宽表格横向滚动。
- **图片与图标**：`static/favicon.svg`、`static/apple-touch-icon.png`、`static/images/og.png`；后两者可用 `python scripts/generate_social_assets.py` 重新生成。
- **主题**：`themes/paper` 保留 Paper 的 MIT 许可与原始文件；站点覆盖了页面模板和样式。若不需要定制，也可以把 `theme` 改回 Paper 的默认布局。

## 部署到 GitHub Pages

仓库已包含 `.github/workflows/deploy.yml`：推送到 `main` 或手动运行工作流后，它会安装 Hugo Extended 0.172.4、执行 `hugo --gc --minify`，并通过官方 Pages actions 发布 `public/`。

当前配置指向 **项目站点**：

```toml
baseURL = "https://adrian-mo61.github.io/mxhblog/"
```

步骤：

1. 在 GitHub 创建名为 `mxhblog` 的公开仓库；
2. 推送本地 `main` 分支；
3. 在仓库 **Settings → Pages → Build and deployment** 把 Source 设为 **GitHub Actions**；
4. 等待 `Deploy Hugo site to GitHub Pages` 工作流完成，访问 `https://adrian-mo61.github.io/mxhblog/`。

如果改成其他仓库名、自定义域名或用户主页仓库（`<用户名>.github.io`），需要同步修改 `hugo.toml` 的 `baseURL`，再重新推送。

## 许可与致谢

- [Hugo](https://gohugo.io/) · [Paper](https://github.com/nanxiaobei/hugo-paper)，Paper 采用 MIT 许可，见 `themes/paper/LICENSE`。
- [Noto Serif SC](https://github.com/notofonts/noto-cjk)，采用 SIL Open Font License 1.1，许可全文见 `static/fonts/OFL.txt`。
- 站点文章与原创视觉为示例内容，可自行替换。
