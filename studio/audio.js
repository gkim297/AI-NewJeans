/* Korean syllable sampler. Its CV and VC units are synthesized by MeloTTS.
   Voiced grains follow the score; unvoiced attacks keep their original timing. */
(() => {
  "use strict";
  const rate = 22050;
  const sourceRate = 16000;
  const TAU = Math.PI * 2;
  const decoded = new Map();
  const neutral = [0,1,1,1,4,4,4,7,8,1,16,8,8,8,17,8,16,17,17,7,7,21,7,7,1,7,17,7];
  const carry = [null,[0,0],[0,1],[1,9],[0,2],[4,12],[4,18],[0,3],[0,5],[8,0],
    [8,6],[8,7],[8,9],[8,16],[8,17],[8,18],[0,6],[0,7],[17,9],[0,9],
    [0,10],null,[0,12],[0,14],[0,15],[0,16],[0,17],[0,18]];
  const clamp = (v,a,b) => Math.min(b,Math.max(a,v));
  const hz = n => 440 * 2 ** ((n-69)/12);
  const char = (l,v,c) => String.fromCharCode(0xAC00+(l*21+v)*28+c);

  function pronunciation(text) {
    const syllables = [];
    for (const symbol of text.normalize('NFC')) {
      const n = symbol.charCodeAt(0)-0xAC00;
      if (n >= 0 && n < 11172) {
        syllables.push({l:Math.floor(n/588), v:Math.floor(n/28)%21, c:n%28, space:false});
      } else if (/[\s\p{P}~…]/u.test(symbol)) {
        if (syllables.length) syllables[syllables.length-1].space = true;
      } else {
        throw Error("가창할 영어·숫자·기호는 한글 발음으로 풀어 써 주세요.");
      }
    }
    if (!syllables.length || syllables.length > 24)
      throw Error("가창할 가사는 한 줄에 한글 1~24음절로 입력해 주세요.");
    for (let i=0; i<syllables.length; i++) {
      const cur=syllables[i], next=syllables[i+1];
      if (!next) {cur.c=neutral[cur.c]; break;}
      if (cur.c && next.l===11 && carry[cur.c]) {
        const former=cur.c;
        [cur.c,next.l]=carry[former];
        if (next.v===20 && [7,25].includes(former)) next.l=former===7?12:14;
        if (former===27) next.l=11;
      } else if (cur.c) {
        const aspirate = {0:15,3:16,7:17,12:14};
        if ([6,15,27].includes(cur.c) && next.l in aspirate) {
          next.l=aspirate[next.l]; cur.c=cur.c===6?4:cur.c===15?8:0;
        } else if (next.l===18 && [1,7,17].includes(neutral[cur.c])) {
          next.l={1:15,7:16,17:17}[neutral[cur.c]]; cur.c=0;
        } else if ([2,6].includes(next.l)) {
          cur.c=({1:21,7:4,17:16})[neutral[cur.c]] ?? cur.c;
        } else if (cur.c===4 && next.l===5) {
          cur.c=8;
        } else if (cur.c===8 && next.l===2) {
          next.l=5;
        } else if ([1,7,17].includes(neutral[cur.c])) {
          next.l=({0:1,3:4,7:8,9:10,12:13})[next.l] ?? next.l;
        }
      }
      cur.c=neutral[cur.c];
    }
    return syllables;
  }

  function unit(ch) {
    if (decoded.has(ch)) return decoded.get(ch);
    const raw=globalThis.StudioVoiceBank?.[ch];
    if (!raw) throw Error("한국어 보컬 음원을 불러오지 못했어요. 페이지를 다시 열어 주세요.");
    const bytes=atob(raw[0]), pcm=new Float32Array(bytes.length);
    for (let i=0; i<pcm.length; i++) {
      const byte=bytes.charCodeAt(i);
      const s=byte>=128?byte-256:byte;
      pcm[i]=Math.sign(s)*(256**(Math.abs(s)/127)-1)/255;
    }
    const sample={pcm, marks:raw[1]};
    decoded.set(ch,sample);
    return sample;
  }

  function read(pcm,pos) {
    const n=Math.floor(pos);
    if (n<0 || n+1>=pcm.length) return 0;
    return pcm[n]+(pcm[n+1]-pcm[n])*(pos-n);
  }

  function stretch(source,n,note,tail,previous) {
    const {pcm,marks}=source, voice=new Float32Array(n), weights=new Float32Array(n);
    const first=marks[0], last=marks[marks.length-1];
    // The nucleus and trailing consonant are retained from a vowel+coda unit.
    const cropStart=tail ? Math.round(first+(last-first)*.43) : 0;
    const cropEnd=pcm.length-1;
    const natural=(cropEnd-cropStart)/sourceRate;
    const seconds=n/rate;
    const begin=Math.min(seconds*.44,Math.max(0,(first-cropStart)/sourceRate)+.060);
    const release=Math.min(seconds*.45,tail?.155:.050,natural*.46);
    const releaseSource=release*sourceRate;
    const beginSource=Math.min(begin*sourceRate,(cropEnd-cropStart)*.46);
    const sourceTime=t => {
      if (t < begin) return cropStart+t/Math.max(.0001,begin)*beginSource;
      if (t > seconds-release) return cropEnd-(seconds-t)*sourceRate;
      const fraction=(t-begin)/Math.max(.0001,seconds-release-begin);
      return cropStart+beginSource+fraction*(cropEnd-releaseSource-cropStart-beginSource);
    };
    let marker=0;
    for (let at=0; at<n;) {
      const t=at/rate;
      const pitch=note + (!tail && previous!==undefined ? clamp(previous-note,-2,2)*Math.exp(-t/.027) : 0)
        + .10*Math.sin(TAU*5*t)*clamp((t-.13)*5,0,1);
      const period=rate/hz(pitch), src=sourceTime(t);
      while (marker+1<marks.length && Math.abs(marks[marker+1]-src)<Math.abs(marks[marker]-src)) marker++;
      const mid=marks[marker], delta=Math.abs(src-mid);
      if (delta < sourceRate*.016) {
        const a=marks[Math.max(0,marker-1)], b=marks[Math.min(marks.length-1,marker+1)];
        const width=Math.round(clamp((b-a)/(marker>0 && marker+1<marks.length?2:1),sourceRate/650,sourceRate/60)*rate/sourceRate);
        const radius=Math.ceil(Math.max(width,period));
        for (let k=-radius;k<=radius;k++) {
          const index=Math.round(at)+k;
          if (index<0 || index>=n) continue;
          const w=.5+.5*Math.cos(Math.PI*k/radius);
          voice[index]+=w*read(pcm,mid+k*sourceRate/rate);
          weights[index]+=w;
        }
      }
      at+=period;
    }
    // Crossfade to the untouched consonant wherever there are no voiced grains.
    for (let i=0;i<n;i++) {
      const coverage=Math.min(1,weights[i]/.85);
      const dry=read(pcm,sourceTime(i/rate));
      const s=weights[i]>.001?voice[i]/weights[i]:dry;
      voice[i]=(s*coverage+dry*(1-coverage))*Math.min(1,i/44,(n-i)/100);
    }
    return voice;
  }

  function sing(s,seconds,note,previous) {
    const cv=unit(char(s.l,s.v,0));
    const count=Math.max(80,Math.round(seconds*rate));
    if (!s.c) return stretch(cv,count,note,false,previous);
    const overlap=Math.min(Math.round(.028*rate),Math.floor(count*.15));
    const coda=Math.round(Math.min(count*.47, (.13+([4,8,16,21].includes(s.c)?.055:0))*rate));
    const offset=count-coda;
    const head=stretch(cv,offset+overlap,note,false,previous);
    const ending=stretch(unit(char(11,s.v,s.c)),coda,note,true,note);
    const samples=new Float32Array(count);
    samples.set(head);
    for (let i=0;i<coda;i++) {
      const blend=Math.min(1,i/overlap);
      samples[offset+i]=samples[offset+i]*(1-blend)+ending[i]*blend;
    }
    return samples;
  }

  const linesA=[
    [64,66,69,71,69,66,64,62], [66,67,69,67,66,64,62,64,66,64,62],
    [64,66,67,69,71,69,74,71,69], [64,66,69,71,69,66,64,62]
  ];
  const linesB=[
    [69,67,64,62,64,67,69,67], [67,64,62,60,62,64,65,64],
    [65,67,69,72,71,69,67,64], [69,67,64,62,64,65,62,60]
  ];
  function events(syllables, melody, row) {
    const contour = (melody ? linesB : linesA)[row];
    const weights = syllables.map((s, i) => {
      if (i === syllables.length-1) return 2.5;
      return (s.space ? 1.32 : 1) * (melody && i%3 === 0 ? 1.16 : 1);
    });
    const weightSum = weights.reduce((a,b) => a+b, 0);
    let at = 0;
    return syllables.map((s,i) => {
      const beat = at;
      const span = 7.55 * weights[i] / weightSum;
      at += span;
      const index = Math.round(i*(contour.length-1)/Math.max(1,syllables.length-1));
      const length = span - Math.min(.12, span*(s.space ? .14 : .055));
      return {s, note: contour[index], beat, length};
    });
  }

  function arrangement(beat,melody,left,right) {
    let state=melody?1947:1049;
    const noise=() => {state=(Math.imul(1664525,state)+1013904223)>>>0; return state/2147483648-1;};
    function add(start,beats,pan,sound) {
      const pos=Math.round(start*beat*rate);
      const size=Math.min(Math.ceil(beats*beat*rate),left.length-pos);
      const l=Math.sqrt((1-pan)*.5), r=Math.sqrt((1+pan)*.5);
      for (let i=0;i<size;i++) {
        const t=i/rate;
        const s=sound(t,i)*Math.min(1,(size-i)/150);
        left[pos+i]+=s*l; right[pos+i]+=s*r;
      }
    }
    function keys(at,note,length,pan,volume) {
      const f=hz(note);
      add(at,length,pan,t=>{
        const th=TAU*f*t;
        const timbre=Math.sin(th+.80*Math.exp(-6*t)*Math.sin(2*th))+.14*Math.sin(th*3);
        return volume*timbre*Math.min(1,t/.012)*Math.exp(-2.55*t);
      });
    }
    function bass(at,note,span) {
      const f=hz(note);
      add(at,span,0,t=>.19*(Math.sin(TAU*f*t)+.22*Math.sin(TAU*2*f*t))
        *Math.min(1,t/.019)*Math.exp(-2.9*t));
    }
    const chords=melody?[[48,55,59,64],[45,52,55,60],[41,48,52,57],[43,50,53,59]]:
      [[50,57,61,66],[47,54,57,62],[43,50,54,59],[45,52,55,61]];
    for (let bar=0;bar<9;bar++) {
      const notes=chords[Math.floor(Math.max(0,bar-1)/2)];
      const start=bar*4;
      const strokes=melody?[0,2.5]:[0,1.75,3];
      for (const stroke of strokes) {
        notes.forEach((n,j)=>keys(start+stroke+.021*j,n+12,1.55,(j-1.5)*.34,.092));
      }
      if (melody) {
        for (let k=0;k<4;k++) keys(start+.5+k,notes[(k+bar)%4]+24,.55,.44,.035);
      }
      if (!bar) continue;
      for (const k of melody?[0,2.75]:[0,2.5]) {
        bass(start+k,notes[0]-12,1.45);
        add(start+k,.52,0,t=>.29*Math.exp(-21*t)*Math.sin(TAU*(46*t+1.5*(1-Math.exp(-39*t)))));
      }
      for (const k of [1,3]) {
        let last=0;
        add(start+k,.36,.16,t=>{
          const current=noise(), hi=current-last; last=current;
          return .11*hi*Math.exp(-36*t)+.07*Math.sin(TAU*179*t)*Math.exp(-33*t);
        });
      }
      for (let k=.5;k<4;k++) {
        let last=0;
        add(start+k,.26,-.4,t=>{
          const current=noise(), hi=current-last;last=current;
          return .047*hi*Math.exp(-55*t);
        });
      }
    }
  }

  function wav(channels) {
    const frames=channels[0].length, count=channels.length;
    const buffer=new ArrayBuffer(44+frames*count*2), view=new DataView(buffer);
    const label=(at,s)=>{ for(let i=0;i<s.length;i++)view.setUint8(at+i,s.charCodeAt(i)); };
    label(0,"RIFF"); view.setUint32(4,buffer.byteLength-8,true); label(8,"WAVE");
    label(12,"fmt "); view.setUint32(16,16,true); view.setUint16(20,1,true);
    view.setUint16(22,count,true); view.setUint32(24,rate,true);
    view.setUint32(28,rate*count*2,true); view.setUint16(32,count*2,true);
    view.setUint16(34,16,true); label(36,"data"); view.setUint32(40,frames*count*2,true);
    let peak=.01;
    for (const ch of channels) for (const s of ch) peak=Math.max(peak,Math.abs(s));
    const gain=.94/peak;
    for(let i=0,j=44;i<frames;i++) for(const ch of channels) {
      view.setInt16(j,Math.round(ch[i]*gain*32767),true); j+=2;
    }
    return new Blob([buffer],{type:"audio/wav"});
  }

  async function perform(lines,melody) {
    if (!Array.isArray(lines) || lines.length!==4 || lines.some(l=>typeof l!=="string"))
      throw Error("후렴 네 줄을 입력해 주세요.");
    if (melody!==0 && melody!==1) throw Error("멜로디를 선택해 주세요.");
    const syllables=lines.map(pronunciation);
    const score=syllables.map((s,i)=>events(s,melody,i));
    const beat=60/(melody?96:104);
    const frames=Math.ceil(38*beat*rate);
    const voice=new Float32Array(frames);
    for(let row=0;row<4;row++) {
      let prev;
      for(const {s,note,beat:at,length} of score[row]) {
        const samples=sing(s,length*beat,note,prev);
        const start=Math.round((4+row*8+at)*beat*rate);
        for(let i=0;i<samples.length;i++) voice[start+i]+=samples[i];
        prev=note;
      }
      await new Promise(resolve=>setTimeout(resolve,0));
    }
    return mixTracks(voice, melody);
  }

  function mixTracks(voice, melody) {
    const frames = voice.length;
    const beat = 60/(melody ? 96 : 104);
    if (frames !== Math.ceil(38*beat*rate)) throw Error("보컬 트랙 길이를 확인해 주세요.");
    const left=new Float32Array(frames), right=new Float32Array(frames);
    arrangement(beat,melody,left,right);
    const lTap=Math.round(.116*rate),rTap=Math.round(.185*rate);
    for(let i=0;i<frames;i++) {
      left[i]=Math.tanh(left[i]+voice[i]*.66+(i>=lTap?.072*voice[i-lTap]:0));
      right[i]=Math.tanh(right[i]+voice[i]*.66+(i>=rTap?.065*voice[i-rTap]:0));
    }
    return {solo:wav([voice]),mix:wav([left,right])};
  }

  globalThis.StudioAudio=Object.freeze({
    render:(lines,melody)=>perform(lines,melody),
    mixTracks,
    score:(lines,melody)=>lines.map((line,row)=>events(pronunciation(line),melody,row).map(
      ({s,note,beat,length})=>[char(s.l,s.v,s.c),note,beat,length]))
  });
})();
