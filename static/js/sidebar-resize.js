// Fork: drag the right edge of the recordings sidebar to resize it (desktop only,
// >= 1024px). Width is kept per browser in localStorage; double-click the edge to
// reset to the theme's default. Works across all UI themes by overriding the
// sidebar width and the main pane's offset from one variable, --sb-user-w.
(function () {
    const KEY = 'sidebarWidth';
    const MIN = 240;
    const maxW = () => Math.max(MIN, Math.round(window.innerWidth * 0.6));
    const root = document.documentElement;

    const style = document.createElement('style');
    style.textContent = `
@media (min-width: 1024px) {
  html.sb-resized .sidebar,
  html.sb-resized .sidebar-content-wrapper { width: var(--sb-user-w) !important; }
  html.sb-resized .main-content.sidebar-open { padding-left: var(--sb-user-w) !important; }
  html.sb-resized[data-ui-theme="classic"] .main-content.sidebar-open,
  html.sb-resized[data-ui-theme="cards"] .main-content.sidebar-open { padding-left: 0 !important; margin-left: var(--sb-user-w) !important; }
  html.sb-resized .fixed.left-80 { left: var(--sb-user-w) !important; }
  .sb-resize-handle { position: absolute; top: 0; right: -3px; width: 6px; height: 100%;
    cursor: col-resize; z-index: 5; }
  .sb-resize-handle:hover, html.sb-dragging .sb-resize-handle { background: var(--border-focus, rgba(100,100,255,.35)); }
  html.sb-dragging, html.sb-dragging * { cursor: col-resize !important; user-select: none !important; }
  html.sb-dragging .sidebar, html.sb-dragging .main-content { transition: none !important; }
}
@media (max-width: 1023px) { .sb-resize-handle { display: none; } }
`;
    document.head.appendChild(style);

    function apply(w) {
        if (w) {
            root.style.setProperty('--sb-user-w', w + 'px');
            root.classList.add('sb-resized');
        } else {
            root.style.removeProperty('--sb-user-w');
            root.classList.remove('sb-resized');
        }
    }

    const saved = parseInt(localStorage.getItem(KEY), 10);
    if (saved >= MIN) apply(Math.min(saved, maxW()));

    function attach() {
        const sb = document.querySelector('aside.sidebar');
        if (!sb || sb.querySelector(':scope > .sb-resize-handle')) return;
        const h = document.createElement('div');
        h.className = 'sb-resize-handle';
        h.title = 'Drag to resize, double-click to reset';
        h.addEventListener('pointerdown', (e) => {
            if (e.button !== 0) return;
            e.preventDefault();
            h.setPointerCapture(e.pointerId);
            const left = sb.getBoundingClientRect().left;
            root.classList.add('sb-dragging');
            const move = (ev) => {
                const w = Math.round(Math.min(maxW(), Math.max(MIN, ev.clientX - left)));
                apply(w);
            };
            const up = () => {
                root.classList.remove('sb-dragging');
                h.removeEventListener('pointermove', move);
                h.removeEventListener('pointerup', up);
                const cur = parseInt(root.style.getPropertyValue('--sb-user-w'), 10);
                if (cur) localStorage.setItem(KEY, String(cur));
            };
            h.addEventListener('pointermove', move);
            h.addEventListener('pointerup', up);
        });
        h.addEventListener('dblclick', () => { localStorage.removeItem(KEY); apply(null); });
        sb.appendChild(h);
    }

    // Vue renders the sidebar after load and may re-create it; keep a handle on it.
    new MutationObserver(attach).observe(document.documentElement, { childList: true, subtree: true });
    document.addEventListener('DOMContentLoaded', attach);
})();
