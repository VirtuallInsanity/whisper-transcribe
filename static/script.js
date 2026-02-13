(() => {
  const btnStart = document.getElementById('btnStart');
  const btnStop = document.getElementById('btnStop');
  const btnClear = document.getElementById('btnClear');
  const statusPill = document.getElementById('statusPill');

  const transcriptionDiv = document.getElementById('transcription');
  const translationDiv = document.getElementById('translation');

  let pollingTimer = null;
  let isRunning = false;

  function setStatus(txt) {
    statusPill.textContent = txt;
  }

  function hasSelectionInside(el) {
    const sel = window.getSelection?.();
    if (!sel || sel.rangeCount === 0) return false;
    const range = sel.getRangeAt(0);
    return el.contains(range.commonAncestorContainer);
  }

  function userIsInteracting(el) {
    return document.activeElement === el || hasSelectionInside(el);
  }

  async function pollOnce() {
    // Do not overwrite a box while user is selecting/copying inside it
    const lockTranscription = userIsInteracting(transcriptionDiv);
    const lockTranslation = userIsInteracting(translationDiv);

    // 1) transcription
    if (!lockTranscription) {
      try {
        const r = await fetch('/get_transcription');
        const j = await r.json();
        const nextText = j.transcription || '';
        if (transcriptionDiv.textContent !== nextText) {
          transcriptionDiv.textContent = nextText;
        }
      } catch (e) {
        console.warn('poll transcription error', e);
      }
    }

    // 2) translation (backend endpoint will be implemented later)
    if (!lockTranslation) {
      try {
        const r = await fetch('/get_translation');
        if (r.ok) {
          const j = await r.json();
          const nextText = j.translation || '';
          if (translationDiv.textContent !== nextText) {
            translationDiv.textContent = nextText;
          }
        } else {
          // Until backend exists, keep it empty (no hard error spam)
          // translationDiv.textContent = translationDiv.textContent;
        }
      } catch (e) {
        // Don't spam console every 500ms until backend is ready
        // console.warn('poll translation error', e);
      }
    }
  }

  function startPolling() {
    stopPolling();
    pollingTimer = setInterval(pollOnce, 500);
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
    // Clear UI only; backend will repopulate on next poll if still running.
    transcriptionDiv.textContent = '';
    translationDiv.textContent = '';
  });

  // initial
  setStatus('idle');
})();