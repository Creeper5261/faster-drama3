# WebUI v2 preview

This branch keeps the shipped Python workspace usable during the move to Svelte 5.
The first component owns the reference list. It uses normal document flow, observes
groups of rows near the viewport, and keeps the focused group mounted. The editor,
history, playback, batch workflow and engine API still use their shared controllers.

Use Node 22.12+ and start the local studio backend first. In this directory run
```sh
npm ci
npm run check
npm run dev
```

The preview listens on http://127.0.0.1:64395/ and forwards local API requests to
127.0.0.1:64294. Set PORT and FD3_PORT to change those ports. Restart the preview
after editing the sources. It serves a build snapshot without HMR. To record interaction timing for up to 20 minutes, start both the backend and preview with `FD3_UI_TRACE=1`. Timing events go to the backend log.

The two origins have separate browser history and drafts. Both use the same local
reference library, batch projects, and engine. Edit a project in one tab at a time.
To use isolated test data, run `python tests/workspace_v2.py` from the repository root
after building. This requires Playwright for Python and Microsoft Edge and uses a
temporary library and the test engine.

Buttons have fixed roles. Generation is the primary workspace action, imports and
project tools are secondary, and navigation uses text controls. A foreground action
in a dialog stays primary for that dialog. Enabled state is independent of role.

On Windows, npm run dev and the portable launcher open a dedicated Edge profile.
Settings → 生成与播放 → 界面 GPU 加速 defaults to off. Save, close all workspace
Edge windows and relaunch to apply. Both modes share this profile. The switch
controls browser rendering only. Manually opened tabs follow their browser settings.
Run node preview.mjs to serve the preview without opening a window.
Use npm run open to reopen an already running preview in the dedicated profile.
