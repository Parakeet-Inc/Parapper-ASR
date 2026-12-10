import { existsSync, readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import type { Plugin } from "vite";

// These npm releases omit the license text declared in their package metadata.
const supplementalLicenses: Readonly<Record<string, string>> = {
  "@mantine/core@7.14.3": "mantine-7.14.3.txt",
  "@mantine/hooks@7.14.3": "mantine-7.14.3.txt",
  "@mantine/notifications@7.14.3": "mantine-7.14.3.txt",
  "@mantine/store@7.14.3": "mantine-7.14.3.txt",
  "react-remove-scroll-bar@2.3.8": "react-remove-scroll-bar-2.3.8.txt",
  "use-composed-ref@1.4.0": "use-composed-ref-1.4.0.txt",
};

function packageDirectory(moduleId: string): string | undefined {
  const file = moduleId.split("?")[0];
  if (!file.replaceAll("\\", "/").includes("/node_modules/")) return;
  for (
    let directory = dirname(file);
    dirname(directory) !== directory;
    directory = dirname(directory)
  ) {
    const manifest = join(directory, "package.json");
    if (!existsSync(manifest)) continue;
    const info = JSON.parse(readFileSync(manifest, "utf8"));
    if (info.name && info.version) return directory;
  }
}

export function browserJavascriptLicenses(supplements: string): Plugin {
  return {
    name: "parapper-browser-javascript-licenses",
    apply: "build",
    generateBundle(_options, output) {
      const packages = new Set<string>();
      for (const item of Object.values(output)) {
        if (item.type !== "chunk") continue;
        for (const moduleId of Object.keys(item.modules)) {
          const directory = packageDirectory(moduleId);
          if (directory) packages.add(directory);
        }
      }
      const missing: string[] = [];
      const notices = Array.from(packages, (directory) => {
        const { name, version, license } = JSON.parse(
          readFileSync(join(directory, "package.json"), "utf8"),
        );
        const files = readdirSync(directory, { withFileTypes: true }).filter(
          (file) =>
            file.isFile() &&
            /^(licen[sc]e|notice|copying)(\.|$)/i.test(file.name),
        );
        const supplemental = supplementalLicenses[`${name}@${version}`];
        if (!files.length && !supplemental) missing.push(`${name} ${version}`);
        return [
          `${name} ${version} (${license})`,
          ...files.map((file) =>
            readFileSync(join(directory, file.name), "utf8"),
          ),
          ...(supplemental
            ? [readFileSync(join(supplements, supplemental), "utf8")]
            : []),
        ].join("\n");
      });
      if (missing.length)
        this.error(`No license text found for ${missing.sort().join(", ")}`);
      notices.push(
        "Google Material Symbols (Apache-2.0)\n" +
          readFileSync(join(supplements, "material-symbols.txt"), "utf8"),
      );
      this.emitFile({
        type: "asset",
        fileName: "licenses/javascript-dependencies.txt",
        source: notices.sort().join("\n\n"),
      });
    },
  };
}
