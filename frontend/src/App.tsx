import { useEffect, useLayoutEffect } from "react";
import { MotionConfig, motion } from "motion/react";
import { FloatingDock } from "@/components/layout/FloatingDock";
import { ResizeHandles } from "@/components/layout/ResizeHandles";
import { Sidebar } from "@/components/layout/Sidebar";
import { TitleBar } from "@/components/layout/TitleBar";
import { WindowBackdrop } from "@/components/layout/WindowBackdrop";
import { GlassToaster } from "@/components/liquid-glass/glass-toast";
import { TooltipProvider } from "@/components/ui/tooltip";
import { isDesktopHost } from "@/lib/bridge";
import { VIEW_TRANSITION } from "@/lib/motion";
import { cn } from "@/lib/utils";
import { AppProvider, useAppStore } from "@/store/appStore";
import { useScoreWorkspace } from "@/store/scoreWorkspace";
import { useSubtitleWorkspace } from "@/store/subtitleWorkspace";
import { useVirtualLibrary } from "@/store/virtualLibrary";
import { AssetsView } from "@/views/AssetsView";
import { CloseConfirmDialog } from "@/views/CloseConfirmDialog";
import { EnvironmentView } from "@/views/EnvironmentView";
import { NewJobView } from "@/views/NewJobView";
import { ProgressView } from "@/views/ProgressView";
import { ScoreView } from "@/views/ScoreView";
import { SubtitleTailDock, SubtitleTailView } from "@/views/SubtitleTailView";

function WorkspaceShell() {
  const { ready, activeView, isMaximized, runtime } = useAppStore();
  const isFullHeightView = activeView === "progress";
  const isSubtitleTail = activeView === "subtitle-tail";
  const isScore = activeView === "score";
  const subtitles = useSubtitleWorkspace(ready && isSubtitleTail && !runtime.busy);
  const score = useScoreWorkspace(isScore, subtitles.busy);
  const library = useVirtualLibrary(ready, activeView, runtime.busy || score.busy || score.pending || subtitles.busy);

  useLayoutEffect(() => {
    document.documentElement.dataset.maximized = isMaximized ? "true" : "false";
  }, [isMaximized]);

  useEffect(() => {
    if (!ready) return;
    if (isDesktopHost()) delete document.documentElement.dataset.previewBackdrop;
    else document.documentElement.dataset.previewBackdrop = "true";
  }, [ready]);

  return (
    <MotionConfig reducedMotion="user">
      <TooltipProvider delayDuration={300}>
        <div className="window-viewport">
          <ResizeHandles />

          <div className="window-shell">
            <WindowBackdrop />

            {/* Interactive Chrome & Workspace Layers */}
            <div className="relative z-10 flex min-h-0 flex-1 flex-col overflow-hidden">
              <TitleBar scoreBusy={score.busy} />

              <div className="flex min-h-0 flex-1 overflow-hidden">
                <Sidebar />

                <div className="glass-canvas relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
                  <main
                    className={cn(
                      "min-h-0 flex-1 px-7 pt-5",
                      isFullHeightView
                        ? "flex flex-col overflow-hidden pb-[86px]"
                        : "studio-scroll overflow-y-auto",
                      !isFullHeightView && (isScore ? "pb-6" : "pb-[94px]"),
                      (isSubtitleTail || isScore) && "overflow-x-hidden"
                    )}
                  >
                    <motion.div
                      key={activeView}
                      initial={{ opacity: 0, y: 8, filter: "blur(5px)", scale: 0.995 }}
                      animate={{ opacity: 1, y: 0, filter: "blur(0px)", scale: 1 }}
                      transition={VIEW_TRANSITION}
                      className={cn(isFullHeightView && "flex flex-1 min-h-0 flex-col")}
                    >
                      {activeView === "new-job" && <NewJobView library={library.sourceState} />}
                      {isSubtitleTail && <SubtitleTailView workspace={subtitles} scoreBusy={score.busy} />}
                      {isScore && <ScoreView workspace={score} library={library.sourceState} />}
                      {activeView === "progress" && <ProgressView />}
                      {activeView === "assets" && <AssetsView library={library} />}
                      {activeView === "environment" && <EnvironmentView scoreBusy={score.busy || score.pending} />}
                    </motion.div>
                  </main>

                  {isSubtitleTail && <SubtitleTailDock workspace={subtitles} scoreBusy={score.busy} />}
                  {!isSubtitleTail && !isScore && <FloatingDock subtitleBusy={subtitles.busy} scoreBusy={score.busy} />}
                </div>
              </div>
            </div>
          </div>

          <CloseConfirmDialog />
          <GlassToaster
            gather={false}
            side="top"
            align="center"
            offset={isMaximized ? 54 : 56}
            className="studio-toaster"
            title="工作台通知"
            aria-label="工作台通知"
            labels={{ less: "收起", clear: "清除" }}
          />
        </div>
      </TooltipProvider>
    </MotionConfig>
  );
}

export default function App() {
  return (
    <AppProvider>
      <WorkspaceShell />
    </AppProvider>
  );
}
