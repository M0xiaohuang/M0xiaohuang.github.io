# 莫小荒

一个用 [Hugo](https://gohugo.io/) 构建的中文个人博客，线上地址是 [m0xiaohuang.github.io](https://m0xiaohuang.github.io/)。

界面使用 [PaperModX](https://github.com/reorx/hugo-PaperModX) 主题，整体样式和页面结构参考 [elderlyaugustus 的博客](https://elderlyaugustus.github.io/)。按照当前需求，只保留「文章 / 归档 / 系列 / 关于」四个栏目，并额外提供 RSS 订阅；没有标签、分类和站内搜索。

## 当前状态

目前站内有一篇文章；之后每次发布或修改文章，文章列表、归档、系列、RSS 和 GitHub Pages 都会自动更新。

> 具体写作与发布步骤请看 [更新博客.md](更新博客.md)。

## 页面结构

| 地址 | 内容 |
| --- | --- |
| `/` | 首页：个人资料卡（头像、昵称、简介、社交图标、「文章」「关于」按钮） |
| `/posts/` | 文章：所有文章按时间倒序分页 |
| `/archives/` | 归档：按年份和月份列出全部文章 |
| `/series/` | 系列：由文章的 `series` 字段自动汇总 |
| `/about/` | 关于本站与作者 |
| `/index.xml` | 全站 RSS；文章列表页的 RSS 链接与首页资料卡的 RSS 图标指向这里 |

顶部导航为「文章 / 归档 / 系列 / 关于」，站点标题「莫小荒」链接回首页。自动明暗模式随系统设置切换，标题右侧有手动切换按钮。

## 主题与自定义

主题源码以文件形式保存在 `themes/PaperModX`（PaperModX 提交 `6f9714c`，MIT 许可），不需要额外克隆子模块。根目录的覆盖与扩展文件很少：

- `layouts/partials/extend_head.html`：文章没有封面图时补一张默认的社交分享图。
- `layouts/_default/rss.xml`：站点的 RSS 模板。
- `assets/css/extended/highlight.css`：预先编译好的代码高亮配色（Hugo 0.172 已移除内置 Sass，所以这里直接放 CSS）。
- `assets/css/extended/custom.css`：参考站同款的版心宽度和正文字号（正文 1080px / 18px）。

为了在 Hugo 0.172.4 上构建，主题里还做了几处小修补：用 `resources.GetRemote` 代替已移除的 `getJSON`；用 `hugo.Data` 代替已移除的 `.Site.Data`；去掉 Sass 管线改读 CSS；修正中文标题的侧边目录滚动高亮（原脚本用 `encodeURI` 匹配 `href`，中文标题匹配不到）。

`hugo.toml` 中只启用了 `series` 一个分类法，因此不会生成标签页或分类页。RSS 菜单、文章列表标题旁的 RSS 图标和首页卡片里的 RSS 图标都可以订阅。

## 本地运行

需要 **Hugo Extended 0.172.4**（与 GitHub Actions 中一致）。页面字体由 PaperMod 使用系统字体，本地构建不需要 Node.js。

```powershell
# 在工作区根目录，打开 http://127.0.0.1:1313/
.\.tools\hugo\hugo.exe server --bind 127.0.0.1 --port 1313 --baseURL http://127.0.0.1:1313/ --buildDrafts
```

如果本机没有 `.tools` 中的 Hugo，可将命令开头的路径换成你已安装的 `hugo`：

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
title: "第一篇文章"
date: 2026-12-22T09:00:00+08:00
summary: "一两句话的摘要。"
---

正文从这里开始。
```

- `summary` 可选；不写时自动取正文开头作为摘要。
- `series` 可选；写 `series: ["系列名"]` 后，文章会归入该系列。
- 不写标签、分类和旧的 `featured` 字段：站点只保留文章、归档、系列、关于。
- 设置 `draft: true` 的文章不会发布；`date` 也不要写未来时间。

更完整的步骤见 [更新博客.md](更新博客.md)。

## 图标与图片

- `static/favicon.ico`、`favicon-16x16.png`、`favicon-32x32.png`、`apple-touch-icon.png` 是站点图标。
- `static/images/og.png` 是 1200×630 的分享图。
- 这些图片以及 `static/images/logo.jpg` 可以用 `python scripts/generate_social_assets.py <LXGWWenKai-Light.ttf>` 重新生成。
- 页面不再加载霞鹜文楷字体文件，字体只用于生成「莫」字品牌的图标和分享图；其 OFL 许可保留在 `static/fonts/OFL-LXGWWenKai.txt`。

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
