import type { Transition } from "motion/react";

/**
 * Unified @motiondotdev perceptual spring curves inspired by Yanis Lebzar's tactile UI language.
 * Motion v12 native `visualDuration` + `bounce` ensures crisp, warm, organic deceleration.
 */
export const SPRING_SNAPPY: Transition = {
  type: "spring",
  visualDuration: 0.24,
  bounce: 0.16,
};

export const SPRING_SMOOTH: Transition = {
  type: "spring",
  visualDuration: 0.34,
  bounce: 0.12,
};

export const SPRING_GENTLE: Transition = {
  type: "spring",
  visualDuration: 0.44,
  bounce: 0.08,
};

export const SPRING_SLIDE: Transition = {
  type: "spring",
  stiffness: 430,
  damping: 34,
  mass: 0.85,
};

export const VIEW_TRANSITION: Transition = {
  type: "spring",
  visualDuration: 0.32,
  bounce: 0.06,
};

export const ERROR_SHAKE_KEYFRAMES = [0, -6, 6, -4, 4, -1.5, 0];

export const ERROR_SHAKE_TRANSITION: Transition = {
  duration: 0.42,
  ease: [0.36, 0.07, 0.19, 0.97],
};
