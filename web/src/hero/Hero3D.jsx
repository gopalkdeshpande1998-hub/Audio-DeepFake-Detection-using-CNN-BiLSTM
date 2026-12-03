// Hero scene (React Three Fiber): a "voice orb" whose surface ripples like a waveform, ringed by a circular
// equalizer of 64 bars. It mirrors the app state that main.js broadcasts on `vg:state`:
//   idle      slow breathing, cyan/violet
//   busy      faster ripple (website) — paused on the phone so the on-device model gets the CPU/GPU
//   real/fake orb and bars ease to green / red
// Loaded lazily (hero/mount.jsx) only when WebGL works, and frozen when off screen or on reduced motion.
import { Canvas, useFrame } from "@react-three/fiber";
import { motion, AnimatePresence } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";

const PALETTE = {
  idle: [new THREE.Color("#0891b2"), new THREE.Color("#7c3aed")],
  busy: [new THREE.Color("#0891b2"), new THREE.Color("#2563eb")],
  real: [new THREE.Color("#059669"), new THREE.Color("#0891b2")],
  fake: [new THREE.Color("#dc2626"), new THREE.Color("#db2777")],
};
const BARS = 64;

function Orb({ mode, detail }) {
  const mesh = useRef();
  const mat = useRef();
  const base = useMemo(() => new THREE.IcosahedronGeometry(1, detail), [detail]);
  const rest = useMemo(() => Float32Array.from(base.attributes.position.array), [base]);
  const target = useRef({ a: PALETTE.idle[0].clone(), b: PALETTE.idle[1].clone() });

  useFrame((s, dt) => {
    const t = s.clock.elapsedTime;
    const speed = mode === "busy" ? 2.6 : 1;
    const amp = mode === "busy" ? 0.11 : 0.06;
    const pos = base.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromArray(rest, i * 3);
      const n = Math.sin(v.x * 3.1 + t * 1.3 * speed) * Math.cos(v.y * 2.7 + t * 0.9 * speed) + Math.sin(v.z * 4 + t * 1.7 * speed) * 0.5;
      v.multiplyScalar(1 + amp * n);
      pos.setXYZ(i, v.x, v.y, v.z);
    }
    pos.needsUpdate = true;
    base.computeVertexNormals();
    const [a, b] = PALETTE[mode] || PALETTE.idle;
    target.current.a.lerp(a, Math.min(1, dt * 3));
    target.current.b.lerp(b, Math.min(1, dt * 3));
    mat.current.color.copy(target.current.a);
    mat.current.emissive.copy(target.current.b).multiplyScalar(0.35);
    mesh.current.rotation.y += dt * 0.15 * speed;
    // pointer parallax
    mesh.current.rotation.x = THREE.MathUtils.lerp(mesh.current.rotation.x, s.pointer.y * 0.35, 0.05);
    mesh.current.rotation.z = THREE.MathUtils.lerp(mesh.current.rotation.z, -s.pointer.x * 0.2, 0.05);
  });
  useEffect(() => () => base.dispose(), [base]);

  return (
    <mesh ref={mesh} geometry={base}>
      <meshPhysicalMaterial ref={mat} roughness={0.25} metalness={0.15} clearcoat={1} clearcoatRoughness={0.2} sheen={0.6} />
    </mesh>
  );
}

function Equalizer({ mode }) {
  const group = useRef();
  const bars = useRef([]);
  const col = useRef(new THREE.Color("#0891b2"));
  const items = useMemo(() => Array.from({ length: BARS }, (_, i) => (i / BARS) * Math.PI * 2), []);
  useFrame((s, dt) => {
    const t = s.clock.elapsedTime * (mode === "busy" ? 2.4 : 1);
    col.current.lerp((PALETTE[mode] || PALETTE.idle)[0], Math.min(1, dt * 3));
    bars.current.forEach((m, i) => {
      if (!m) return;
      const h = 0.18 + 0.5 * Math.abs(Math.sin(i * 0.45 + t * 2.1) * Math.cos(i * 0.21 - t * 1.3));
      m.scale.y = THREE.MathUtils.lerp(m.scale.y, h, 0.2);
      m.material.color.copy(col.current);
    });
    group.current.rotation.z -= dt * 0.08;
  });
  return (
    <group ref={group} rotation={[Math.PI / 2.4, 0, 0]}>
      {items.map((a, i) => (
        <mesh key={i} ref={(m) => (bars.current[i] = m)} position={[Math.cos(a) * 1.75, Math.sin(a) * 1.75, 0]} rotation={[0, 0, a - Math.PI / 2]}>
          <boxGeometry args={[0.05, 1, 0.05]} />
          <meshStandardMaterial transparent opacity={0.85} roughness={0.4} />
        </mesh>
      ))}
    </group>
  );
}

const CHIPS = {
  idle: ["WavLM-Base+", "CNN-BiLSTM-Att", "0.16 s segments"],
  busy: ["Decoding 16 kHz", "Scoring 4-s windows", "Labelling segments"],
  real: ["Verdict: REAL", "Bona fide speech"],
  fake: ["Verdict: SYNTHETIC", "Check flagged regions"],
};

export default function Hero3D({ native }) {
  const host = useRef();
  const [mode, setMode] = useState("idle");
  const [visible, setVisible] = useState(true);
  const reduce = useMemo(() => matchMedia("(prefers-reduced-motion: reduce)").matches, []);

  useEffect(() => {
    const on = (e) => setMode(e.detail);
    addEventListener("vg:state", on);
    const io = new IntersectionObserver(([en]) => setVisible(en.isIntersecting), { threshold: 0.01 });
    io.observe(host.current);
    return () => { removeEventListener("vg:state", on); io.disconnect(); };
  }, []);

  // On the phone the model runs on-device: stop rendering while it works.
  const paused = !visible || reduce || (native && mode === "busy");

  return (
    <div ref={host} className="hero3d-in">
      <Canvas
        dpr={[1, native ? 1.5 : 2]}
        camera={{ position: [0, 0, 5.2], fov: 42 }}
        frameloop={paused ? "demand" : "always"}
        gl={{ antialias: true, alpha: true, powerPreference: "low-power" }}
        aria-hidden="true"
      >
        <ambientLight intensity={0.9} />
        <directionalLight position={[3, 4, 5]} intensity={2.2} />
        <directionalLight position={[-4, -2, -3]} intensity={0.8} color="#a5b4fc" />
        <Orb mode={mode} detail={native ? 10 : 18} />
        <Equalizer mode={mode} />
      </Canvas>
      <div className="hero-chips" aria-hidden="true">
        <AnimatePresence mode="popLayout">
          {(CHIPS[mode] || CHIPS.idle).map((c, i) => (
            <motion.span
              key={mode + c}
              className={`hchip hchip-${i}`}
              data-mode={mode}
              initial={reduce ? false : { opacity: 0, y: 12, scale: 0.9 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -8, scale: 0.95 }}
              transition={{ type: "spring", stiffness: 260, damping: 22, delay: reduce ? 0 : 0.08 * i }}
              whileHover={{ y: -3 }}
            >
              {c}
            </motion.span>
          ))}
        </AnimatePresence>
      </div>
    </div>
  );
}
