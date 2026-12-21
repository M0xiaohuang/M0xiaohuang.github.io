/* 首页站内搜索：首次输入时懒加载 index.json，纯前端过滤 */
(function () {
  var input = document.getElementById("search-input");
  var box = document.getElementById("search-results");
  var content = document.getElementById("home-content");
  if (!input || !box || !content) return;

  var index = null;
  var loading = false;

  function load() {
    if (index || loading) return;
    loading = true;
    fetch(input.dataset.index)
      .then(function (r) { return r.json(); })
      .then(function (data) {
        index = data;
        loading = false;
        if (input.value.trim()) render(input.value.trim());
      })
      .catch(function () { loading = false; });
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function escReg(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function mark(text, q) {
    var safe = esc(text);
    var terms = q.trim().split(/\s+/).filter(Boolean).map(escReg);
    if (!terms.length) return safe;
    var re = new RegExp("(" + terms.join("|") + ")", "gi");
    return safe.replace(re, "<mark>$1</mark>");
  }

  function search(q) {
    var terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    var hits = [];
    for (var i = 0; i < index.length; i++) {
      var p = index[i];
      var title = (p.title || "").toLowerCase();
      var tags = (p.tags || []).join(" ").toLowerCase();
      var series = (p.series || []).join(" ").toLowerCase();
      var summary = (p.summary || "").toLowerCase();
      var body = (p.content || "").toLowerCase();
      var score = 0;
      var ok = true;
      for (var t = 0; t < terms.length; t++) {
        var term = terms[t];
        if (title.indexOf(term) > -1) score += 10;
        else if (tags.indexOf(term) > -1 || series.indexOf(term) > -1) score += 5;
        else if (summary.indexOf(term) > -1) score += 3;
        else if (body.indexOf(term) > -1) score += 1;
        else { ok = false; break; }
      }
      if (ok && score > 0) hits.push({ p: p, s: score });
    }
    hits.sort(function (a, b) { return b.s - a.s; });
    return hits;
  }

  function render(q) {
    if (!q) {
      box.hidden = true;
      box.innerHTML = "";
      content.hidden = false;
      return;
    }
    if (!index) { load(); return; }
    var hits = search(q).slice(0, 10);
    var html = '<p class="search-meta">找到 ' + hits.length + ' 篇与「' + esc(q) + '」相关的文章</p>';
    if (!hits.length) {
      html += '<p class="search-empty">没有找到相关文章，换个关键词试试？</p>';
    } else {
      html += hits.map(function (h) {
        return '<a class="post-row" href="' + h.p.url + '">' +
          '<div class="row-top"><time>' + h.p.date + '</time><h3>' + mark(h.p.title, q) + '</h3></div>' +
          (h.p.summary ? '<p class="desc">' + mark(h.p.summary, q) + '</p>' : '') +
          '</a>';
      }).join("");
    }
    box.innerHTML = html;
    box.hidden = false;
    content.hidden = true;
  }

  var timer = null;
  input.addEventListener("input", function () {
    clearTimeout(timer);
    var q = input.value.trim();
    if (q && !index) load();
    timer = setTimeout(function () { render(input.value.trim()); }, 150);
  });
  input.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      clearTimeout(timer);
      input.value = "";
      render("");
      input.blur();
    }
  });
})();
