import { cn } from "@/lib/utils";

interface AppLogoProps {
  className?: string;
}

export function AppLogo({ className }: AppLogoProps) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 256 256"
      fill="none"
      className={cn("shrink-0", className)}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="logo-bg" x1="128" y1="12" x2="128" y2="244" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#252c3c" />
          <stop offset="46%" stopColor="#121620" />
          <stop offset="100%" stopColor="#080a0f" />
        </linearGradient>
        <radialGradient id="logo-sheen" cx="50%" cy="6%" r="68%" fx="50%" fy="4%">
          <stop offset="0%" stopColor="#f1f5f9" stopOpacity="0.24" />
          <stop offset="52%" stopColor="#94a3b8" stopOpacity="0.06" />
          <stop offset="100%" stopColor="#000000" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="logo-rim" x1="128" y1="12" x2="128" y2="244" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ffffff" stopOpacity="0.38" />
          <stop offset="35%" stopColor="#cbd5e1" stopOpacity="0.14" />
          <stop offset="100%" stopColor="#ffffff" stopOpacity="0.06" />
        </linearGradient>
        <linearGradient id="logo-clip-r" x1="140" y1="84" x2="210" y2="128" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ffffff" />
          <stop offset="100%" stopColor="#cbd5e1" />
        </linearGradient>
        <linearGradient id="logo-clip-l" x1="46" y1="84" x2="112" y2="128" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#e2e8f0" stopOpacity="0.58" />
          <stop offset="100%" stopColor="#94a3b8" stopOpacity="0.32" />
        </linearGradient>
        <linearGradient id="logo-sub-r" x1="140" y1="138" x2="202" y2="170" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#e2e8f0" stopOpacity="0.82" />
          <stop offset="100%" stopColor="#94a3b8" stopOpacity="0.5" />
        </linearGradient>
        <linearGradient id="logo-sub-l" x1="60" y1="138" x2="112" y2="170" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#cbd5e1" stopOpacity="0.4" />
          <stop offset="100%" stopColor="#64748b" stopOpacity="0.22" />
        </linearGradient>
        <linearGradient id="logo-playhead" x1="128" y1="50" x2="128" y2="204" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ffffff" />
          <stop offset="68%" stopColor="#e2e8f0" />
          <stop offset="100%" stopColor="#94a3b8" stopOpacity="0.72" />
        </linearGradient>
      </defs>
      <rect x="12" y="12" width="232" height="232" rx="54" fill="url(#logo-bg)" />
      <rect x="12" y="12" width="232" height="232" rx="54" fill="url(#logo-sheen)" />
      <rect x="13.5" y="13.5" width="229" height="229" rx="52.5" stroke="url(#logo-rim)" strokeWidth="3" />
      <line x1="38" y1="106" x2="218" y2="106" stroke="#ffffff" strokeOpacity="0.07" strokeWidth="2" strokeLinecap="round" />
      <line x1="38" y1="154" x2="218" y2="154" stroke="#ffffff" strokeOpacity="0.06" strokeWidth="2" strokeLinecap="round" />
      <rect x="44" y="86" width="70" height="40" rx="12" fill="url(#logo-clip-l)" stroke="#ffffff" strokeOpacity="0.26" strokeWidth="2" />
      <rect x="142" y="86" width="70" height="40" rx="12" fill="url(#logo-clip-r)" />
      <rect x="62" y="138" width="52" height="32" rx="10" fill="url(#logo-sub-l)" stroke="#ffffff" strokeOpacity="0.18" strokeWidth="2" />
      <rect x="142" y="138" width="56" height="32" rx="10" fill="url(#logo-sub-r)" />
      <rect x="124.5" y="66" width="7" height="136" rx="3.5" fill="url(#logo-playhead)" />
      <path
        d="M112 56 C112 52.5 114.8 50 118 50 H138 C141.2 50 144 52.5 144 56 V62 C144 64.5 142.8 66.8 140.7 68.2 L130.9 75 C129.1 76.2 126.9 76.2 125.1 75 L115.3 68.2 C113.2 66.8 112 64.5 112 62 Z"
        fill="#ffffff"
      />
    </svg>
  );
}
