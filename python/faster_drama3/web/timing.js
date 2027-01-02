export function logger(notify) {
  return (() => {
    const id = (s) => document.getElementById(s),
      toggle = id('record'),
      save = id('saveTrace'),
      capacity = 12000;
    let events = [],
      n = 0,
      start = 0,
      enabled = false,
      zone = '',
      last = 0,
      until = 0,
      raf = 0,
      obs = [],
      gaps = 0,
      worst = 0,
      prev = null;
    const live = document.head.dataset.trace === 'on';
    let batch = [], pump, expires, sending = false;
    async function flush() {
      if (sending || !batch.length) return;
      const rows = batch.splice(0,400);
      sending = true;
      try {
        const res = await fetch('/preview/timing',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({rows}),keepalive:true,signal:AbortSignal.timeout(4000)});
        if (res.status===404 && enabled) stopLog();
      } catch {} finally { sending = false; }
    }
    function write(type, area, v = 0, time = performance.now()) {
      if (live && batch.length<800 && (type!=='render' || v>=4) && type!=='scroll')
        batch.push([Math.round(performance.timeOrigin+time),type,area||'page',Math.max(0,Math.round(v*10)/10)]);
      const entry = [Math.round(time - start), type, area, Math.round(10 * v) / 10];
      if (type === 'scroll' && prev?.[1] === type && prev[2] === area && entry[0] - prev[0] < 60) {
        prev[3] = entry[3];
        return;
      }
      events[n++ % capacity] = prev = entry;
    }
    function frame(t) {
      raf = 0;
      if (!enabled || document.hidden) {
        last = 0;
        return;
      }
      if (last && t - last > 32) {
        write('frame-gap', zone, t - last, t);
        gaps++;
        worst = Math.max(worst, t - last);
      }
      last = t;
      if (t < until) raf = requestAnimationFrame(frame);
      else last = 0;
    }
    function handle(e) {
      if (!enabled || document.hidden) return;
      const el = e.target instanceof Element ? e.target : document.body;
      if (el.closest('#diagnostics')) return;
      const area = el.closest('#clip-list,#results,#guide,#editor,#refpanel,#timeline,#books,#settings,#inspect')?.id || 'page';
      zone = area;
      const now = performance.now();
      if (e.type === 'scroll') write('scroll', area, Math.round(el.scrollTop), now);
      else if (e.type === 'wheel') {
        if (now > until || now - e.timeStamp > 16) write('wheel', area, now - e.timeStamp, now);
      } else {
        const action = el.closest(
          '.play,.wave,.takeinfo,.fold,.attach,.older,.keep,#generate,#waveToggle,#dirBtn,#fileBtn,#scope,#search,#refq,#text',
        );
        write(
          e.type,
          area +
            (action
              ? '/' +
                (action.id ||
                  ['play', 'wave', 'takeinfo', 'fold', 'attach', 'older', 'keep'].find((k) =>
                    action.classList.contains(k),
                  ))
              : ''),
          now - e.timeStamp,
          now,
        );
      }
      until = now + 750;
      if (!raf) raf = requestAnimationFrame(frame);
    }
    const types = ['scroll', 'wheel', 'pointerdown', 'click', 'input', 'change'];
    function hide() {
      if (document.hidden) {
        cancelAnimationFrame(raf);
        raf = last = 0;
      }
      write(document.hidden ? 'hidden' : 'visible', 'page');
    }
    let heartbeat = 0;
    function startLog() {
      events = [];
      prev = null;
      n = last = until = gaps = worst = 0;
      start = performance.now();
      enabled = true;
      if (live) {
        write('start','page');
        pump=setInterval(flush,2000);
        expires=setTimeout(stopLog,1200000);
        if (window.PerformanceObserver?.supportedEntryTypes.includes('resource')) {
          const observer=new PerformanceObserver(list=>{
            for (const e of list.getEntries()) {
              const path=new URL(e.name).pathname;
              if (!['/preview/references','/preview/books','/health','/v1/audio/speech'].includes(path)) continue;
              write('request',path,e.duration,e.startTime);
              for (const stat of e.serverTiming||[]) if (stat.name==='library')
                write('sqlite',path,stat.duration,e.requestStart);
            }
          });
          observer.observe({type:'resource',buffered:true});
          obs.push(observer);
        }
      }
      let pulse = start;
      heartbeat = setInterval(() => {
        const now = performance.now();
        if (!document.hidden && live && now-start>0 && now>until && now-pulse>80)
          write('idle-delay',zone,now-pulse-40,pulse+40);
        if (!document.hidden && now - pulse > 80)
          write('timer-delay', zone || 'page', now - pulse - 40, pulse + 40);
        pulse = now;
      }, 40);
      for (const type of types) document.addEventListener(type, handle, { capture: true, passive: true });
      document.addEventListener('visibilitychange', hide);
      for (const type of ['longtask', 'long-animation-frame', 'event']) {
        if (!window.PerformanceObserver?.supportedEntryTypes.includes(type)) continue;
        const o = new PerformanceObserver((list) => {
          for (const e of list.getEntries())
            if (enabled && e.startTime >= start) {
              if (type === 'event') {
                if (!['click', 'keydown', 'input', 'pointerdown', 'pointerup'].includes(e.name)) continue;
                const area = e.target?.closest?.('#clip-list,#refpanel,#results,#guide,#editor,#timeline,#books')?.id || 'page';
                write(e.name + '-queue', area, e.processingStart - e.startTime, e.startTime);
                write(e.name + '-handler', area, e.processingEnd - e.processingStart, e.startTime);
                write(
                  e.name + '-after',
                  area,
                  Math.max(0, e.duration - e.processingEnd + e.startTime),
                  e.startTime,
                );
              } else write(type, 'page', e.duration, e.startTime);
              if (type === 'long-animation-frame' && e.renderStart > 0) {
                write('before-render', 'page', e.renderStart - e.startTime, e.startTime);
                if (e.styleAndLayoutStart > 0)
                  write(
                    'layout-to-end',
                    'page',
                    Math.max(0, e.startTime + e.duration - e.styleAndLayoutStart),
                    e.startTime,
                  );
              }
              if (type === 'long-animation-frame') {
                if (e.blockingDuration > 0) write('blocking-ms', 'page', e.blockingDuration, e.startTime);
                const forced = e.scripts.reduce((sum, s) => sum + s.forcedStyleAndLayoutDuration, 0);
                if (forced > 0) write('forced-layout', 'page', forced, e.startTime);
              }
              if (type === 'long-animation-frame')
                write(
                  'script-ms',
                  'page',
                  e.scripts.reduce((a, b) => a + b.duration, 0),
                  e.startTime,
                );
            }
        });
        o.observe(type === 'event' ? { type, durationThreshold: 32 } : { type });
        obs.push(o);
      }
      status.textContent = '';
      save.hidden = true;
      toggle.textContent = '停止记录';
      toggle.classList.add('recording');
      toggle.title = '正在记录本页性能，停止后可导出';
    }
    let report;
    const status = document.createElement('small');
    const lastKey = 'fd3-demo-last-timing';
    try {
      if (localStorage.getItem(lastKey + '-available')) {
        save.hidden = false;
        save.textContent = '查看上次记录';
      }
    } catch {}
    window.addEventListener('pagehide', () => {
      if (enabled) stopLog();
    });
    function stopLog() {
      enabled = false;
      clearInterval(heartbeat);
      clearInterval(pump);
      clearTimeout(expires);
      if (live) { write('stop','page'); flush(); }
      cancelAnimationFrame(raf);
      raf = 0;
      for (const type of types) document.removeEventListener(type, handle, true);
      document.removeEventListener('visibilitychange', hide);
      for (const o of obs) o.disconnect();
      obs = [];
      report = {
        version: 3,
        duration_ms: Math.round(performance.now() - start),
        gaps_over_32ms: gaps,
        max_gap_ms: Math.round(worst),
        dropped: Math.max(0, n - capacity),
        columns: ['relative_ms', 'type', 'region', 'duration_or_delay_ms_or_scroll_px'],
        events: n > capacity ? events.slice(n % capacity).concat(events.slice(0, n % capacity)) : events,
      };
      toggle.classList.remove('recording');
      toggle.textContent = '重新记录';
      toggle.title = '重新记录会替换上次未导出的数据';
      save.hidden = false;
      save.textContent = '查看记录';
      save.title = '帧间隔超过 32 毫秒共 ' + gaps + ' 次';

      try {
        localStorage.setItem(lastKey, JSON.stringify(report));
        localStorage.setItem(lastKey + '-available', '1');
      } catch {
        notify('仅本页保留，请先导出记录');
        return;
      }
      notify('记录结束 · 超过 32 ms 的帧间隔 ' + gaps + ' 次');
    }
    if (live) startLog();
    toggle.onclick = () => (enabled ? stopLog() : startLog());
    save.onclick = () => {
      const body = report ? JSON.stringify(report) : localStorage.getItem(lastKey);
      if (!body) return notify('没有可导出的记录');
      const info = JSON.parse(body),
        summary = id('traceStats'),
        timings = info.events.filter((e) => e[1] === 'frame-gap').sort((a, b) => b[3] - a[3]);
      const names = {
        'clip-list': '参考音频',
        results: '生成记录',
        guide: '表达控制',
        editor: '编辑器',
        page: '页面',
        refpanel: '参考区',
        timeline: '历史区',
        source: '已选参考',
      };
      summary.textContent =
        '超过 32 ms 的帧间隔共 ' +
        info.gaps_over_32ms +
        ' 次。' +
        (timings.length
          ? '\n' +
            timings
              .slice(0, 5)
              .map((e) => names[e[2]] + ' · ' + (e[0] / 1000).toFixed(2) + ' 秒处 · ' + e[3] + ' ms')
              .join('\n')
          : '');
      id('rawTrace').hidden = true;
      id('traceReport').showModal();
      id('copyTrace').onclick = async () => {
        try {
          await navigator.clipboard.writeText(body);
          summary.textContent = '记录已复制';
        } catch {
          const a = id('rawTrace');
          a.value = body;
          a.hidden = false;
          a.select();
          summary.textContent = '按 Ctrl+C 复制记录';
        }
      };
      id('writeTrace').hidden = !window.showSaveFilePicker;
      id('writeTrace').onclick = async () => {
        try {
          const h = await window.showSaveFilePicker({ suggestedName: 'fd3-ui-trace-' + Date.now() + '.json' });
          const f = await h.createWritable();
          await f.write(body);
          await f.close();
          if ((await (await h.getFile()).text()) !== body) throw Error();
          summary.textContent = '已写入并校验 ' + h.name;
        } catch (e) {
          summary.textContent =
            e.name === 'AbortError' ? '取消保存，记录仍在本页' : '无法确认写入，请复制或下载记录';
        }
      };
      id('downloadTrace').onclick = () => {
        summary.textContent = '已请求下载，请在下载目录确认文件。';
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([body], { type: 'application/json' }));
        a.download = 'fd3-ui-trace.json';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 3000);
      };
    };
    return (area, t) => {
      if (enabled) write(area.startsWith('playback-') ? 'audio' : 'render', area, performance.now() - t, t);
    };
  })();
}
