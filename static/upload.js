const get = id => document.getElementById(id);
const dialog = document.querySelector('dialog');
const files = get('files');
const notice = get('notice');
get('choose').onclick = () => files.click();
files.onchange = () => {
  if (!files.files.length) return;
  document.querySelector('output').textContent = Array.from(files.files, f => f.name).join(', ');
  dialog.showModal();
};
get('cancel').onclick = () => dialog.close();
get('switch').onclick = event => {
  const table = get('catalog').classList.toggle('table');
  event.target.textContent = table ? 'Карточки' : 'Таблица';
};
get('confirm').onsubmit = async event => {
  event.preventDefault();
  dialog.close();
  get('choose').disabled = true;
  notice.textContent = 'Загружаем снимки…';
  try {
    const response = await fetch('/upload', {method:'POST', body:new FormData(get('upload'))});
    if (response.status === 413) throw Error('Размер загрузки превышает 256 МБ');
    const result = await response.json();
    if (!result.success) throw Error(result.error);
    while (true) {
      const task = await (await fetch('/task-status/' + result.task_id)).json();
      notice.textContent = task.message;
      if (task.status === 'completed' || task.status === 'partial') {
        sessionStorage.setItem('summary', 'Обработано снимков: ' + task.done + ' из ' + task.total + '. Добавлено участков: ' + task.records);
        location.assign('/');
        return;
      }
      if (task.status === 'error') break;
      await new Promise(resolve => setTimeout(resolve, 1200));
    }
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    files.value = '';
    get('choose').disabled = false;
  }
};
notice.textContent = sessionStorage.getItem('summary') || '';
sessionStorage.removeItem('summary');
