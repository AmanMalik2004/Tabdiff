// One floating tooltip for the whole app, driven by a tiny external store.
import { useLayoutEffect, useRef, useSyncExternalStore } from "react";

let state = { open: false, x: 0, y: 0, content: null };
const subs = new Set();
const emit = () => subs.forEach(fn => fn());

export const tip = {
  show(e, content) { state = { open: true, x: e.clientX, y: e.clientY, content }; emit(); },
  hide() { if (state.open) { state = { ...state, open: false }; emit(); } },
};

export function Tooltip() {
  const s = useSyncExternalStore(fn => { subs.add(fn); return () => subs.delete(fn); }, () => state);
  const ref = useRef(null);
  useLayoutEffect(() => {
    const el = ref.current; if (!el || !s.open) return;
    const w = el.offsetWidth, h = el.offsetHeight;
    el.style.left = Math.min(window.innerWidth - w - 8, s.x + 14) + "px";
    el.style.top = (s.y - h - 12 < 8 ? s.y + 16 : s.y - h - 12) + "px";
  });
  return <div id="tip" ref={ref} role="status" style={{ opacity: s.open ? 1 : 0 }}>{s.content}</div>;
}

export const Sw = ({ color, style }) => <span className="sw" style={{ background: color, ...style }} />;
