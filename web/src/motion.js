// Motion layer for the vanilla app (main.js keeps all logic):
//   GSAP (+ ScrollTrigger) hero entrance timeline, hero parallax on scroll, verdict count-up, section reveals
//   Motion (vanilla)      spring micro-interactions, inView triggers for the reveals
//   React Three Fiber     3D hero, loaded lazily (hero/mount.jsx) only when WebGL is available
// Everything is skipped or reduced to a static state under prefers-reduced-motion.
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { animate, inView, press } from "motion";

gsap.registerPlugin(ScrollTrigger);
const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Broadcast the app state to the 3D hero: idle | busy | real | fake. */
export const setScene = (mode) => dispatchEvent(new CustomEvent("vg:state", { detail: mode }));

function webgl() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch { return false; }
}

export function initMotion({ native }) {
  const el = document.getElementById("hero3d");
  if (el && webgl()) {
    // after first paint: React + three.js are a separate chunk and do not delay the upload form
    const go = () => import("./hero/mount.jsx").then((m) => m.mountHero(el, native)).catch(() => el.remove());
    "requestIdleCallback" in window ? requestIdleCallback(go, { timeout: 800 }) : setTimeout(go, 200);
  } else el?.classList.add("hero3d-static");

  if (!reduce()) {
    gsap.timeline({ defaults: { ease: "power3.out", duration: 0.7 } })
      .from(".hdr .eyebrow", { y: 14, autoAlpha: 0 })
      .from(".hdr h1", { y: 22, autoAlpha: 0 }, "-=.5")
      .from(".hdr p", { y: 16, autoAlpha: 0 }, "-=.5")
      .from(".hero-stats > *", { y: 14, autoAlpha: 0, stagger: 0.07 }, "-=.45")
      .from(".upload", { y: 26, autoAlpha: 0, duration: 0.8 }, "-=.55")
      .from("#hero3d", { scale: 0.92, autoAlpha: 0, duration: 1.1 }, 0.1);
  }

  // ScrollTrigger: the orb drifts up and fades as the page scrolls past the hero
  if (!reduce() && el) gsap.to(el, { yPercent: -18, autoAlpha: 0.35, ease: "none",
    scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });

  // Motion: springy press feedback on every button (delegated, so buttons rendered later get it too)
  press(".btn", (b) => {
    if (b.disabled || reduce()) return;
    animate(b, { scale: 0.96 }, { type: "spring", stiffness: 600, damping: 30 });
    return () => animate(b, { scale: 1 }, { type: "spring", stiffness: 500, damping: 18 });
  });
}

/** Spring a newly shown element in (file card, progress panel). */
export function popIn(node) {
  if (!node || reduce()) return;
  animate(node, { opacity: [0, 1], y: [10, 0], scale: [0.98, 1] }, { type: "spring", stiffness: 320, damping: 26 });
}

let triggers = [];
/** After a result renders: count up the verdict numbers, fill the meter, reveal sections on scroll. */
export function revealResult(root) {
  triggers.forEach((stop) => stop());
  triggers = [];
  if (reduce()) return;
  const v = root.querySelector(".verdict");
  if (v) {
    const tl = gsap.timeline({ defaults: { ease: "power3.out" } });
    tl.from(v, { y: 24, autoAlpha: 0, duration: 0.6 })
      .from(v.querySelector(".w"), { letterSpacing: "0.12em", autoAlpha: 0, duration: 0.7 }, "-=.35")
      .from(v.querySelectorAll(".track > .r, .track > .f"), { width: 0, duration: 0.9, ease: "power2.inOut" }, "-=.5")
      .from(v.querySelectorAll(".facts > div"), { y: 10, autoAlpha: 0, stagger: 0.05, duration: 0.4 }, "-=.6");
    const b = v.querySelector(".ring .lbl b");
    if (b) {
      const end = parseFloat(b.textContent);
      const o = { n: 0 };
      tl.to(o, { n: end, duration: 1.1, ease: "power2.out", onUpdate: () => (b.textContent = `${o.n.toFixed(1)}%`) }, 0.15);
    }
  }
  // Scroll reveals: Motion's inView (IntersectionObserver) decides when, GSAP animates. IntersectionObserver
  // stays correct when canvases resize the page after render, where ScrollTrigger's cached offsets did not.
  root.querySelectorAll(".sec, .panel, .flag, .note:not([hidden])").forEach((n) => {
    if (n.closest(".verdict")) return;
    gsap.set(n, { autoAlpha: 0, y: 28 });
    triggers.push(inView(n, () => { gsap.to(n, { autoAlpha: 1, y: 0, duration: 0.6, ease: "power2.out" }); }, { margin: "0px 0px -6% 0px" }));
  });
}
