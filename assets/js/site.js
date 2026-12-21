(() => {
  const root = document.documentElement;
  const storageKey = 'mxh-theme';

  // Theme toggle
  const themeButton = document.querySelector('.theme-toggle');
  const applyTheme = (theme, persist) => {
    root.setAttribute('data-theme', theme);
    if (persist) {
      try {
        localStorage.setItem(storageKey, theme);
      } catch (error) {}
    }
    if (themeButton) {
      themeButton.setAttribute('aria-label', theme === 'dark' ? '切换到浅色模式' : '切换到深色模式');
      themeButton.setAttribute('title', theme === 'dark' ? '切换到浅色模式' : '切换到深色模式');
    }
  };

  applyTheme(root.getAttribute('data-theme') === 'dark' ? 'dark' : 'light', false);

  if (themeButton) {
    themeButton.addEventListener('click', () => {
      applyTheme(root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark', true);
    });
  }

  if (window.matchMedia) {
    const scheme = window.matchMedia('(prefers-color-scheme: dark)');
    const onSchemeChange = (event) => {
      let saved = null;
      try {
        saved = localStorage.getItem(storageKey);
      } catch (error) {}
      if (!saved) {
        applyTheme(event.matches ? 'dark' : 'light', false);
      }
    };
    if (scheme.addEventListener) {
      scheme.addEventListener('change', onSchemeChange);
    } else if (scheme.addListener) {
      scheme.addListener(onSchemeChange);
    }
  }

  // Mobile navigation
  const navButton = document.querySelector('.nav-toggle');
  const primaryNav = document.getElementById('primary-nav');
  const setNav = (open) => {
    if (!navButton) return;
    document.body.toggleAttribute('data-nav-open', open);
    navButton.setAttribute('aria-expanded', String(open));
    navButton.setAttribute('aria-label', open ? '关闭导航' : '打开导航');
  };

  if (navButton && primaryNav) {
    navButton.addEventListener('click', () => {
      setNav(!document.body.hasAttribute('data-nav-open'));
    });
    primaryNav.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => setNav(false));
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && document.body.hasAttribute('data-nav-open')) {
        setNav(false);
        navButton.focus();
      }
    });
    window.addEventListener('resize', () => {
      if (window.innerWidth > 860) setNav(false);
    });
  }

  // Reading progress
  const progress = document.querySelector('[data-reading-progress]');
  if (progress) {
    let ticking = false;
    const updateProgress = () => {
      const scrollable = document.documentElement.scrollHeight - window.innerHeight;
      const ratio = scrollable > 0 ? Math.min(1, Math.max(0, window.scrollY / scrollable)) : 0;
      progress.style.transform = `scaleX(${ratio})`;
      ticking = false;
    };
    window.addEventListener(
      'scroll',
      () => {
        if (!ticking) {
          ticking = true;
          window.requestAnimationFrame(updateProgress);
        }
      },
      { passive: true }
    );
    updateProgress();
  }

  // Highlight the current heading in the table of contents
  const tocLinks = Array.from(document.querySelectorAll('.article-toc a[href^="#"]'));
  if (tocLinks.length) {
    const headings = tocLinks
      .map((link) => {
        const id = decodeURIComponent(link.getAttribute('href').slice(1));
        return document.getElementById(id);
      })
      .filter(Boolean);

    let tocTicking = false;
    const updateToc = () => {
      let active = headings[0];
      for (const heading of headings) {
        if (heading.getBoundingClientRect().top <= 150) active = heading;
        else break;
      }
      tocLinks.forEach((link) => {
        const matches = active && link.getAttribute('href') === `#${active.id}`;
        link.classList.toggle('is-active', Boolean(matches));
        if (matches) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      });
      tocTicking = false;
    };
    window.addEventListener(
      'scroll',
      () => {
        if (!tocTicking) {
          tocTicking = true;
          window.requestAnimationFrame(updateToc);
        }
      },
      { passive: true }
    );
    updateToc();
  }

  // Add copy buttons to code blocks
  document.querySelectorAll('.article-body .highlight').forEach((block) => {
    const code = block.querySelector('code');
    if (!code) return;

    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'code-copy';
    button.textContent = '复制';
    button.setAttribute('aria-label', '复制代码');

    button.addEventListener('click', async () => {
      const text = code.innerText.replace(/\n$/, '');
      let copied = false;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(text);
          copied = true;
        }
      } catch (error) {}
      if (!copied) {
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        try {
          copied = document.execCommand('copy');
        } catch (error) {}
      }
      button.textContent = copied ? '已复制' : '复制失败';
      window.setTimeout(() => {
        button.textContent = '复制';
      }, 1800);
    });

    block.appendChild(button);
  });

  // Make wide tables scroll horizontally instead of breaking the layout
  document.querySelectorAll('.article-body table').forEach((table) => {
    if (table.parentElement && table.parentElement.classList.contains('table-scroll')) return;
    const wrapper = document.createElement('div');
    wrapper.className = 'table-scroll';
    table.parentNode.insertBefore(wrapper, table);
    wrapper.appendChild(table);
  });
})();
