import { ShieldAlert, X } from "lucide-react";
import {
  GlassDialog, GlassDialogClose, GlassDialogContent, GlassDialogDescription,
  GlassDialogFooter, GlassDialogIcon, GlassDialogTitle,
} from "@/components/liquid-glass/glass-dialog";
import { useAppStore } from "@/store/appStore";

export function CloseConfirmDialog() {
  const { closeDialogOpen, setCloseDialogOpen, confirmStopAndClose } = useAppStore();
  return (
    <GlassDialog open={closeDialogOpen} onOpenChange={setCloseDialogOpen}>
      <GlassDialogContent className="studio-dialog">
        <GlassDialogIcon className="text-[var(--status-warning)]"><ShieldAlert /></GlassDialogIcon>
        <GlassDialogTitle>关闭自动剪辑工作台</GlassDialogTitle>
        <GlassDialogDescription>
          当前仍有任务正在运行。是否提交安全停止请求，并在当前步骤结束、保存工作记录后自动关闭窗口？
        </GlassDialogDescription>
        <GlassDialogFooter>
          <GlassDialogClose>继续运行</GlassDialogClose>
          <GlassDialogClose variant="destructive" action={confirmStopAndClose}
            className="text-[var(--status-danger)]! dark:bg-white/10 dark:hover:bg-white/15">安全停止并关闭</GlassDialogClose>
        </GlassDialogFooter>
        <GlassDialogClose aria-label="关闭提示" className="absolute right-4 top-4 size-8! p-0!">
          <X aria-hidden />
        </GlassDialogClose>
      </GlassDialogContent>
    </GlassDialog>
  );
}
