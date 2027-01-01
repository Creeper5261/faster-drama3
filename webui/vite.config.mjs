import {defineConfig} from 'vite'
import {svelte} from '@sveltejs/vite-plugin-svelte'
import {readFileSync} from 'node:fs'
const web = new URL('../python/faster_drama3/web/', import.meta.url)
export default defineConfig({
  plugins: [svelte(), {
    name: 'workspace-shell',
    generateBundle() {
      for (const fileName of ['desk.css','book-parser.js','desk.html']) {
        let source = readFileSync(new URL(fileName,web),'utf8')
        if (fileName === 'desk.html') source = source.replace('/desk.js','/workspace.js')
        this.emitFile({type:'asset',fileName:fileName==='desk.html'?'index.html':fileName,source})
      }
    }
  }],
  build:{rollupOptions:{input:'main.ts',output:{entryFileNames:'workspace.js',chunkFileNames:'[name].js'}}}
})
