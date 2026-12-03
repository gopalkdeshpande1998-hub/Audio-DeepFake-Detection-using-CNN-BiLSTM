// Mounts the React Three Fiber hero into #hero3d. Imported dynamically by src/motion.js, so React and three.js
// load after the page is usable and never when WebGL is missing.
import { createRoot } from "react-dom/client";
import Hero3D from "./Hero3D.jsx";

export function mountHero(el, native) {
  const root = createRoot(el);
  root.render(<Hero3D native={native} />);
  return () => root.unmount();
}
