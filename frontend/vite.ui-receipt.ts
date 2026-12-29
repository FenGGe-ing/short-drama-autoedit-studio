import { createHash } from "node:crypto";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { normalizePath, type Plugin } from "vite";

function fingerprint(content: string | Uint8Array) {
  const data = Buffer.from(content);
  return { bytes: data.length, sha256: createHash("sha256").update(data).digest("hex") };
}

// Use the same input set as benchmarks/verify_ui_assets.py, including new/deleted files.
function snapshot(root: string) {
  const names = ["index.html", "package.json", "package-lock.json", "tsconfig.json",
    ...readdirSync(root).filter(name => /^vite\..+\.ts$/.test(name))];
  function visit(dir: string) {
    for (const item of readdirSync(path.join(root, dir), { withFileTypes: true })) {
      const name = `${dir}/${item.name}`;
      if (item.isDirectory()) visit(name);
      else if (item.isFile()) names.push(name);
      else throw new Error(`界面输入不是普通文件：${name}`);
    }
  }
  visit("src");
  visit("public");
  return Object.fromEntries(names.sort().map(name => [name, fingerprint(readFileSync(path.join(root, name)))]));
}

// The receipt lives outside ui_dist. It describes Rollup's actual output, never a
// directory scan that could accidentally bless an old chunk left on disk.
export function uiReceipt(root: string): Plugin {
  let inputs: ReturnType<typeof snapshot>;
  const previewId = normalizePath(path.join(root, "src/lib/virtualLibraryMock.ts"));
  return {
    name: "autoedit-ui-receipt",
    apply: "build",
    enforce: "post",
    buildStart() {
      inputs = snapshot(root);
    },
    writeBundle(options, bundle) {
      if (!options.dir || path.resolve(options.dir) !== path.resolve(root, "../ui_dist")) {
        this.error("工作台构建目录应为 ui_dist。");
      }
      if (JSON.stringify(snapshot(root)) !== JSON.stringify(inputs)) {
        this.error("构建期间界面源码已改变，请重新构建。");
      }
      const files: Record<string, ReturnType<typeof fingerprint>> = {};
      const chunks: Record<string, { imports: string[]; dynamicImports: string[]; assets: string[] }> = {};
      const entries: string[] = [];
      let preview = "";
      for (const item of Object.values(bundle)) {
        files[item.fileName] = fingerprint(item.type === "chunk" ? item.code : item.source);
        if (item.type !== "chunk") continue;
        if (item.isEntry) entries.push(item.fileName);
        if (item.moduleIds.some(id => normalizePath(id) === previewId)) preview = item.fileName;
        const metadata = item.viteMetadata;
        if (!metadata) this.error(`无法核实 Vite 资源依赖：${item.fileName}`);
        chunks[item.fileName] = {
          imports: item.imports,
          dynamicImports: item.dynamicImports,
          assets: [...item.referencedFiles, ...metadata.importedCss, ...metadata.importedAssets],
        };
      }
      for (const [name, info] of Object.entries(inputs)) {
        if (name.startsWith("public/")) files[name.slice("public/".length)] = info;
      }
      if (entries.length !== 1 || !files["index.html"] || !preview ||
          !Object.values(chunks).some(chunk => chunk.dynamicImports.includes(preview))) {
        this.error("工作台缺少唯一入口或虚拟素材库预览动态模块，请核对导入关系。");
      }
      for (const [name, info] of Object.entries(files)) {
        if (fingerprint(readFileSync(path.join(options.dir, name))).sha256 !== info.sha256) {
          this.error(`界面输出与构建内容不符：${name}`);
        }
      }
      const { version } = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8"));
      const receipt = { schema: 1, version, inputs, entry: entries[0], preview, chunks, files };
      mkdirSync(path.join(root, ".cache"), { recursive: true });
      writeFileSync(path.join(root, ".cache/ui-build.json"), JSON.stringify(receipt, null, 2) + "\n");
    },
  };
}
