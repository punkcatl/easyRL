/* easyRL 课程页面脚本：公式、代码高亮、复制、深浅色、目录跟随 */
(function () {
  "use strict";
  var root = document.documentElement;

  // ---- 深浅色 ----
  var toggle = document.querySelector(".theme-toggle");
  if (toggle) {
    toggle.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("rl-theme", next); } catch (e) { /* 本地文件可能禁用存储 */ }
    });
  }

  // ---- KaTeX ----
  if (window.renderMathInElement) {
    var targets = document.querySelectorAll(".section-body, .hero, .lesson-card, .home-hero, .toc");
    targets.forEach(function (el) {
      window.renderMathInElement(el, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
          { left: "$", right: "$", display: false }
        ],
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
        ignoredClasses: ["bk-root", "no-math"],
        throwOnError: false
      });
    });
  }

  // ---- highlight.js ----
  if (window.hljs) {
    document.querySelectorAll("pre code").forEach(function (el) {
      if (!/language-/.test(el.className)) el.classList.add("language-plaintext");
      window.hljs.highlightElement(el);
    });
  }

  // ---- 复制按钮 ----
  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function (ev) {
      ev.preventDefault();
      ev.stopPropagation();
      var block = btn.closest(".codeblock");
      var code = block && block.querySelector("pre code");
      if (!code) return;
      var text = code.innerText;
      var done = function () {
        btn.textContent = "已复制";
        btn.classList.add("copied");
        setTimeout(function () { btn.textContent = "复制"; btn.classList.remove("copied"); }, 1400);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(done);
      } else {
        var ta = document.createElement("textarea");
        ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); done(); } catch (e) { /* ignore */ }
        document.body.removeChild(ta);
      }
    });
  });

  // ---- 目录跟随：高亮当前小节，小车开到对应位置 ----
  var road = document.querySelector(".toc-road");
  var car = document.querySelector(".toc-car");
  var items = Array.prototype.slice.call(document.querySelectorAll(".toc-list > li"));
  var sections = items.map(function (li) { return document.getElementById(li.getAttribute("data-target")); });

  function update() {
    if (!items.length) return;
    var y = window.scrollY + window.innerHeight * 0.28;
    var idx = 0;
    for (var i = 0; i < sections.length; i++) {
      if (sections[i] && sections[i].offsetTop <= y) idx = i;
    }
    if ((window.innerHeight + window.scrollY) >= document.body.scrollHeight - 4) idx = sections.length - 1;
    items.forEach(function (li, i) { li.classList.toggle("active", i === idx); });
    if (car && road) {
      var a = items[idx].querySelector("a");
      var top = items[idx].offsetTop + a.offsetHeight / 2 - car.offsetHeight / 2;
      car.style.top = Math.max(4, top) + "px";
    }
  }
  var ticking = false;
  window.addEventListener("scroll", function () {
    if (!ticking) { ticking = true; requestAnimationFrame(function () { update(); ticking = false; }); }
  }, { passive: true });
  window.addEventListener("resize", update);
  update();
})();
