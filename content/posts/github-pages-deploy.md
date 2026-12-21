---
title: "从本地到 GitHub Pages：一次安静的发布"
date: 2026-12-05T09:00:00+08:00
slug: "github-pages-deploy"
summary: "写完、构建、推送，然后等待一条绿色的勾。把网站交给 GitHub Pages 之后，发布变成了一件不需要额外服务器的事。"
featured: false
cover: "发"
tone: "ochre"
series: ["build-a-blog"]
seriesOrder: 3
tags: ["GitHub", "部署"]
---

当文章在本地看起来没问题之后，下一步就是把它放到互联网上。GitHub Pages 对静态站点很友好：仓库里放源码，剩下的构建和托管都可以交给流水线。

## 先确认构建结果

在推送之前，我会先做一次生产构建，而不是只依赖本地的热更新预览。

```bash
hugo --gc --minify
```

如果站点部署在项目地址下，比如 `https://用户名.github.io/仓库名/`，那么配置里的 `baseURL` 要包含这个仓库名。否则样式和图片可能会去错误的根路径找文件。

打开 `public` 里生成的首页和任意一篇文章，检查导航、字体和图片都正常，再继续下一步。很多“线上和本地不一样”的问题，其实在构建阶段就能发现。

## 让 Actions 负责构建

我在仓库的 `.github/workflows` 下放了一份工作流：每次推送或手动触发时，由它安装 Hugo、生成 `public` 目录，再把结果交给 Pages。

关键点有三个：

- 工作流需要 `pages: write` 和 `id-token: write` 权限；
- 构建产物通过 `actions/upload-pages-artifact` 上传；
- 部署步骤使用 `actions/deploy-pages`，环境设为 `github-pages`。

同一份工作流已经放在这个项目的 `.github/workflows/deploy.yml` 里，可以直接照着改。

## 打开 Pages 开关

仓库创建之后，还需要在 Settings 里告诉 GitHub Pages：站点由 Actions 提供，而不是从某个分支直接读取。

进入 **Settings → Pages → Build and deployment**，把 Source 设为 **GitHub Actions**。之后在 Actions 页面可以手动运行一次工作流，也可以直接推送到 `main` 分支触发。

部署完成后，Actions 的运行摘要里会给出站点地址。第一次访问时可能需要等一两分钟，DNS 和证书生效偶尔会慢一点。

## 发布之后的检查

网站上线之后，我会做三件小事：

1. 用手机和电脑各打开一次，看看排版有没有溢出；
2. 随便点开一篇文章，确认图片和标签链接都能用；
3. 把地址发给一个朋友，看看对方能不能顺利打开。

技术层面的发布其实很简单。真正重要的，是发布之后继续写下一篇。
