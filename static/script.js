(() => {
  const btnStart = document.getElementById('btnStart');
  const btnStop = document.getElementById('btnStop');
  const btnClear = document.getElementById('btnClear');
  const statusPill = document.getElementById('statusPill');
  const transcriptionDiv = document.getElementById('transcription');

  const btnSend = document.getElementById('btnSend');
  const btnStopGen = document.getElementById('btnStopGen');
  const promptInput = document.getElementById('prompt');
  const sseOut = document.getElementById('sseOut');

  let pollingTimer = null;
  let isRunning = false;
  let es = null; // EventSource for DeepSeek demo

  function setStatus(txt) {
    statusPill.textContent = txt;
  }

  function startPolling() {
    stopPolling();
    pollingTimer = setInterval(async () => {
      try {
        const r = await fetch('/get_transcription');
        const j = await r.json();
        transcriptionDiv.textContent = j.transcription || '';
      } catch (e) {
        console.warn('poll error', e);
      }
    }, 1000);
  }
  function stopPolling() {
    if (pollingTimer) {
      clearInterval(pollingTimer);
      pollingTimer = null;
    }
  }

  btnStart.addEventListener('click', async () => {
    try {
      btnStart.disabled = true;
      const r = await fetch('/start_recording', { method: 'POST' });
      const j = await r.json();
      if (j.status === 'started' || j.status === 'already_running') {
        isRunning = true;
        setStatus('recording');
        btnStop.disabled = false;
        startPolling();
      } else {
        btnStart.disabled = false;
      }
    } catch (e) {
      console.error(e);
      btnStart.disabled = false;
    }
  });

  btnStop.addEventListener('click', async () => {
    try {
      btnStop.disabled = true;
      const r = await fetch('/stop_recording', { method: 'POST' });
      await r.json();
    } catch (e) {
      console.error(e);
    } finally {
      isRunning = false;
      setStatus('idle');
      btnStart.disabled = false;
      stopPolling();
    }
  });

  btnClear.addEventListener('click', () => {
    transcriptionDiv.textContent = '';
  });

  // --- SSE DeepSeek demo ---
  btnSend.addEventListener('click', () => {
    const text = (promptInput.value || '').trim();
    if (!text) return;

    sseOut.textContent = '';
    if (es) {
      es.close();
      es = null;
    }
    btnStopGen.disabled = false;

    // Stream from server
    es = new EventSource(`/send_to_deepseek?text=${encodeURIComponent(text)}`);
    es.onmessage = (ev) => {
      if (!ev.data) return;
      if (ev.data === '[DONE]') {
        sseOut.textContent += '\n\n[DONE]';
        btnStopGen.disabled = true;
        es.close();
        es = null;
        return;
      }
      try {
        const payload = JSON.parse(ev.data);
        const token = payload?.choices?.[0]?.delta?.content ?? '';
        sseOut.textContent += token;
        sseOut.scrollTop = sseOut.scrollHeight;
      } catch {
        // not JSON, just append raw
        sseOut.textContent += ev.data;
      }
    };
    es.onerror = () => {
      sseOut.textContent += '\n\n[stream error]';
      btnStopGen.disabled = true;
      es && es.close();
      es = null;
    };
  });

  btnStopGen.addEventListener('click', async () => {
    btnStopGen.disabled = true;
    try {
      await fetch('/stop_generation', { method: 'POST' });
    } catch (e) {
      console.warn(e);
    }
    if (es) {
      es.close();
      es = null;
    }
  });

  // initial
  setStatus('idle');
})();
