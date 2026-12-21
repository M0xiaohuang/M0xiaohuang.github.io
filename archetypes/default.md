---
title: "{{ replace .File.ContentBaseName "-" " " | title }}"
date: {{ .Date }}
draft: true
slug: "{{ .File.ContentBaseName }}"
summary: "用一两句话说明这篇文章在讲什么。"
featured: false
cover: "文"
tone: "red" # red | olive | ochre | ink
series: []
seriesOrder: 1
tags: []
---

在这里开始写正文。
