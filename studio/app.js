(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const draftKey = 'ai-newjeans-studio:chorus:v1';
  const seed = el('seed');
  const result = el('workspace');
  const player = el('player');
  const editor = [];
  let drafts = [];
  let selected = 0;
  let version = 0;
  let outputs = [];
  let worker = null;
  let cancelJob = null;

  function save() {
    try {
      localStorage.setItem(draftKey, JSON.stringify({seed: seed.value, drafts, selected}));
      el('saved').textContent = '이 브라우저에 자동 저장됨';
    } catch {
      el('saved').textContent = '브라우저 저장을 사용할 수 없어요. 가사 TXT로 저장해 주세요.';
    }
  }

  function invalidate() {
    version++;
    if (cancelJob) cancelJob();
    if (worker) worker.terminate();
    cancelJob = worker = null;
    player.pause();
    player.removeAttribute('src');
    player.load();
    for (const track of outputs) {
      URL.revokeObjectURL(track.solo);
      URL.revokeObjectURL(track.mix);
    }
    outputs = [];
    el('render').disabled = false;
    el('mixer').hidden = true;
    el('audio-status').textContent = '';
    el('download-wav').removeAttribute('href');
  }

  function showChoices() {
    el('choices').replaceChildren(...drafts.map((lines, i) => {
      const button = document.createElement('button');
      button.className = 'choice';
      button.type = 'button';
      button.setAttribute('aria-pressed', String(i === selected));
      const heading = document.createElement('strong');
      heading.textContent = '후보 ' + (i + 1);
      button.append(heading);
      for (const line of lines) {
        const item = document.createElement('span');
        item.textContent = line;
        button.append(item);
      }
      button.addEventListener('click', () => {
        if (selected === i) return;
        selected = i;
        invalidate();
        showDraft();
        el('choices').children[i].focus();
        save();
      });
      return button;
    }));
  }

  function showDraft() {
    result.hidden = false;
    showChoices();
    editor.forEach((input, i) => { input.value = drafts[selected][i]; });
  }

  for (let i = 0; i < 4; i++) {
    const label = document.createElement('label');
    label.className = 'lyric-line';
    const title = document.createElement('span');
    title.textContent = (i + 1) + '행';
    const input = document.createElement('input');
    input.className = 'line-input';
    input.maxLength = 120;
    input.addEventListener('input', () => {
      drafts[selected][i] = input.value;
      invalidate();
      showChoices();
      save();
    });
    label.append(title, input);
    el('lines').append(label);
    editor.push(input);
  }

  try {
    const saved = JSON.parse(localStorage.getItem(draftKey));
    if (saved && typeof saved.seed === 'string') {
      seed.value = saved.seed;
      if ([0,1,2].includes(saved.selected) && Array.isArray(saved.drafts) &&
          saved.drafts.length === 3 && saved.drafts.every(lines =>
            Array.isArray(lines) && lines.length === 4 && lines.every(line => typeof line === 'string'))) {
        drafts = saved.drafts;
        selected = saved.selected;
        showDraft();
        el('saved').textContent = '저장한 초안을 열었어요.';
      }
    }
  } catch { /* A fresh draft works when browser storage is unavailable. */ }

  seed.addEventListener('input', save);
  document.querySelectorAll('.examples button').forEach(example => {
    example.addEventListener('click', () => { seed.value = example.textContent; seed.focus(); save(); });
  });

  el('seed-form').addEventListener('submit', event => {
    event.preventDefault();
    if (!seed.value.trim()) { el('notice').textContent = '첫 소절을 입력해 주세요.'; seed.focus(); return; }
    try {
      const next = StudioLyrics.generate(seed.value.trim());
      invalidate();
      drafts = next;
      selected = 0;
      showDraft();
      save();
      el('notice').textContent = '후렴 세 개를 만들었어요. 후보를 고르면 아래에서 수정할 수 있어요.';
      el('choices').scrollIntoView({block:'nearest'});
    } catch (error) { el('notice').textContent = error.message; }
  });

  el('download-lyrics').addEventListener('click', () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(['\uFEFF' + drafts[selected].join('\r\n')], {type:'text/plain;charset=utf-8'}));
    a.download = '후렴-' + (selected + 1) + '.txt';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  });

  function checkLines(lines) {
    for (let i = 0; i < lines.length; i++) {
      const text = lines[i].normalize('NFC');
      const count = (text.match(/[가-힣]/g) || []).length;
      if (!count || count > 24 || /[^가-힣\s\p{P}]/u.test(text)) {
        editor[i].focus();
        throw new Error((i+1) + '행을 확인해 주세요. 한글 1~24음절로 쓰고 영어·숫자는 한글 발음으로 바꿔 주세요.');
      }
    }
  }

  // A file preview also works when the browser disallows file-based workers.
  function makeWorker() {
    const embedded = document.getElementById('render-worker-source');
    if (!embedded && location.protocol === 'file:') return null;
    try {
      if (!embedded) return new Worker('render-worker.js');
      const sources = [...document.querySelectorAll('script[data-synth]'), embedded];
      const url = URL.createObjectURL(new Blob(sources.map(tag => tag.textContent + '\n'), {type:'text/javascript'}));
      const instance = new Worker(url);
      URL.revokeObjectURL(url);
      return instance;
    } catch { return null; }
  }

  async function synthesize(lines, melody, revision) {
    if (!el('engines').hidden && document.querySelector('[name=engine]:checked').value === 'local') {
      const response = await fetch('/api/sing', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({score: StudioAudio.score(lines, melody), melody})
      });
      if (!response.ok) throw new Error('로컬 가창 모델 실행에 실패했어요.');
      return StudioAudio.mixTracks(new Float32Array(await response.arrayBuffer()), melody);
    }
    if (worker) {
      try {
        return await new Promise((resolve, reject) => {
          cancelJob = () => reject(new Error('편집으로 생성이 취소됐어요.'));
          worker.onmessage = ({data}) => data.error ? reject(new Error(data.error)) : resolve(data.tracks);
          worker.onerror = () => reject(new Error('작업 스레드를 시작하지 못했어요.'));
          worker.postMessage({lines, melody});
        });
      } catch (error) {
        if (revision !== version) throw error;
        worker.terminate();
        worker = null;
      } finally { if (revision === version) cancelJob = null; }
    }
    return StudioAudio.render(lines, melody);
  }

  function updatePlayer(keepPosition = true) {
    if (outputs.length !== 2) return;
    const melody = Number(document.querySelector('input[name=melody]:checked').value);
    const track = document.querySelector('input[name=track]:checked').value;
    const label = '멜로디 ' + (melody === 0 ? 'A' : 'B') + ' · ' + (track === 'mix' ? '최종 믹스' : '보컬 단독');
    const position = keepPosition ? player.currentTime || 0 : 0;
    const playing = keepPosition && !player.paused;
    player.onloadedmetadata = () => {
      player.currentTime = Math.min(position, player.duration || 0);
      if (playing) player.play().catch(() => {});
    };
    player.src = outputs[melody][track];
    el('download-wav').href = outputs[melody][track];
    el('download-wav').download = label + '.wav';
    el('now-playing').textContent = label;
  }

  el('render').addEventListener('click', async () => {
    const lines = [...drafts[selected]];
    try { checkLines(lines); } catch (e) { el('audio-status').textContent = e.message; return; }
    invalidate();
    const revision = version;
    worker = makeWorker();
    el('render').disabled = true;
    try {
      for (let melody = 0; melody < 2; melody++) {
        el('audio-status').textContent = '멜로디 ' + (melody === 0 ? 'A' : 'B') + ' 렌더링 중…';
        await new Promise(resolve => setTimeout(resolve, 30));
        if (revision !== version) return;
        const tracks = await synthesize(lines, melody, revision);
        if (revision !== version) return;
        outputs.push({solo: URL.createObjectURL(tracks.solo), mix: URL.createObjectURL(tracks.mix)});
      }
      el('mixer').hidden = false;
      updatePlayer(false);
      el('audio-status').textContent = '두 버전이 준비됐어요.';
    } catch (e) {
      if (revision === version) {
        invalidate();
        el('audio-status').textContent = e.message + ' 가사는 보존됐어요. 다시 시도해 주세요.';
      }
    } finally {
      if (revision === version) {
        if (worker) worker.terminate();
        cancelJob = worker = null;
        el('render').disabled = false;
      }
    }
  });

  document.querySelectorAll('[name=engine]').forEach(input => input.addEventListener('change', invalidate));
  document.querySelectorAll('#mixer input').forEach(input =>
    input.addEventListener('change', () => updatePlayer()));
})();
