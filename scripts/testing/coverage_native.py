"""Add directory disclosures without replacing coverage.py's report or assets."""

from pathlib import Path

NATIVE_SECTIONS = r"""
<style id="decoderlab-directory-style">
#index tr.directory-group td{font-weight:bold}
#index .directory-toggle{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer;text-align:left}
#index tr[hidden]{display:none!important}
</style>
<script id="decoderlab-directory-sections">
(() => {
    function initialize() {
        const table = document.querySelector('table.index');
        if (!table || !table.tBodies.length || typeof window.sortColumn !== 'function' ||
            !window.coverage || typeof coverage.display_covered !== 'function' ||
            typeof window.rowComparator !== 'function' || document.getElementById('group-directories')) return;
        const body = table.tBodies[0];
        const files = [...body.rows];
        if (!files.length || files.some(row => !row.querySelector('td.name a'))) return;
        const originalSort = window.sortColumn;
        const open = new Map();
        const headers = [];
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox'; checkbox.id = 'group-directories'; checkbox.checked = true;
        const label = document.createElement('label');
        label.htmlFor = checkbox.id; label.textContent = 'group directories';
        const control = document.createElement('div'); control.append(checkbox, label);
        document.getElementById('filter_container').append(control);
        const precision = (table.tFoot.rows[0].cells[table.tFoot.rows[0].cells.length-1].textContent.split('.')[1] || '').replace('%','').length;
        let rebuilding = false;
        const observer = new MutationObserver(() => rebuild());
        function observe() { observer.observe(body, {subtree:true, attributes:true, attributeFilter:['class']}); }
        function clear() {
            headers.splice(0).forEach(row => row.remove());
            files.forEach(row => {row.hidden = false;});
        }
        function matches(row) { return !row.classList.contains('hidden'); }
        function summaryRow(path, members, depth, searching) {
            const first = members[0];
            const row = first.cloneNode(false);
            row.className = 'directory-group';
            row.dataset.directory = path;
            const button = document.createElement('button');
            button.type = 'button'; button.className = 'directory-toggle';
            const expanded = searching || open.get(path) === true;
            button.setAttribute('aria-expanded', String(expanded));
            button.textContent = (expanded ? '▾ ' : '▸ ') + path + '/';
            button.title = 'Expand or collapse directory; sorting applies within sections';
            button.addEventListener('click', () => {open.set(path, !expanded); rebuild();});
            [...first.cells].forEach((template, column) => {
                const cell = template.cloneNode(false);
                if (column === 0) {
                    cell.style.paddingLeft = (depth * 12 + 6) + 'px'; cell.append(button);
                } else if (template.classList.contains('spacer')) {
                    cell.textContent = template.textContent;
                } else if (template.dataset.ratio) {
                    let numer = 0, denom = 0;
                    members.forEach(file => {const pair=file.cells[column].dataset.ratio.split(' ').map(Number); numer+=pair[0];denom+=pair[1];});
                    cell.dataset.ratio = numer + ' ' + denom;
                    cell.textContent = coverage.display_covered(denom ? 100*numer/denom : 100, precision) + '%';
                } else {
                    cell.textContent = String(members.reduce((sum,file)=>sum+Number(file.cells[column].textContent),0));
                }
                row.append(cell);
            });
            headers.push(row);
            return {row, expanded};
        }
        function rebuild() {
            if (rebuilding) return;
            rebuilding = true; observer.disconnect();
            try {
                clear();
                if (!checkbox.checked) return;
                const ordered = [...body.rows];
                const sortHeader=table.querySelector('th[aria-sort="ascending"], th[aria-sort="descending"]');
                if (sortHeader) {
                    const column=[...sortHeader.parentElement.cells].indexOf(sortHeader);
                    const direction=sortHeader.getAttribute('aria-sort')==='ascending'?1:-1;
                    ordered.sort((a,b)=>window.rowComparator(a,b,column)*direction);
                }
                const matching = ordered.filter(matches);
                const searching = document.getElementById('filter').value.length > 0 || document.getElementById('hide100').checked;
                function section(path, members, depth, visible) {
                    const summary = summaryRow(path, members, depth, searching);
                    summary.row.hidden = !visible; body.append(summary.row);
                    const folders = new Map(), direct = [];
                    members.forEach(file => {
                        const name = file.dataset.directoryFile;
                        const rest = name.slice(path.length + 1);
                        if (rest.includes('/')) {
                            const child = path + '/' + rest.split('/')[0];
                            if (!folders.has(child)) folders.set(child, []);
                            folders.get(child).push(file);
                        } else direct.push(file);
                    });
                    folders.forEach((items, child)=>section(child,items,depth+1,visible&&summary.expanded));
                    direct.forEach(file=>{file.hidden=!(visible&&summary.expanded);body.append(file);});
                }
                // The original file labels and links are never rewritten.
                matching.forEach(file => {file.dataset.directoryFile=file.cells[0].textContent.trim().replaceAll('\\','/');});
                const roots = new Map();
                matching.forEach(file => {
                    const path=file.dataset.directoryFile;
                    const base=path.includes('/src/decoderlab/') ? path.split('/src/decoderlab/')[0]+'/src/decoderlab' : 'src/decoderlab';
                    const rest=path.slice(base.length+1);
                    const prefix=rest.includes('/') ? base+'/'+rest.split('/')[0] : base;
                    if (!roots.has(prefix)) roots.set(prefix, []);
                    roots.get(prefix).push(file);
                });
                roots.forEach((members,path)=>section(path,members,0,true));
            } finally { rebuilding=false; observe(); }
        }
        // Native sorting must see only original file rows, never directory totals.
        window.sortColumn = function(th) {
            observer.disconnect(); clear();
            try { originalSort(th); } finally { rebuild(); }
        };
        checkbox.addEventListener('change', () => {
            observer.disconnect(); clear();
            const th = table.querySelector('th[aria-sort="ascending"], th[aria-sort="descending"]');
            if (th) {
                const direction=th.getAttribute('aria-sort');
                th.setAttribute('aria-sort', direction==='ascending'?'descending':'ascending');
                originalSort(th);
            }
            rebuild();
        });
        rebuild();
    }
    // Native init first caches file rows, wires filtering and restores sorting.
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded',()=>setTimeout(initialize,0));
    else setTimeout(initialize,0);
})();
</script>
"""


def add_directory_sections(output):
    """Idempotently extend only the native Files index; preserve native assets."""
    path = Path(output) / "index.html"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    if (
        'id="decoderlab-directory-sections"' in text
        or '<table class="index"' not in text
    ):
        return
    # An unrecognized report stays fully native rather than receiving broken UI.
    if 'id="filter_container"' not in text or 'id="hide100"' not in text:
        return
    path.write_text(
        text.replace("</body>", NATIVE_SECTIONS + "\n</body>", 1), encoding="utf-8"
    )
