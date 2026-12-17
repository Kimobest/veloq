use crate::bench::{run_benchmark, BenchParams, BenchReport};
use crate::error::Result;
use crate::index::{IndexStats, SearchHit, SearchMode, SearchRequest, VeloqIndex};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Gauge, List, ListItem, ListState, Paragraph, Row, Table, Wrap,
};
use ratatui::{Frame, Terminal};
use std::io;
use std::time::Duration;

const ORANGE: Color = Color::Rgb(249, 115, 22);
const CYAN: Color = Color::Rgb(6, 182, 212);
const GREEN: Color = Color::Rgb(16, 185, 129);
const VIOLET: Color = Color::Rgb(167, 139, 250);
const MUTED: Color = Color::Rgb(148, 163, 184);
const DIM: Color = Color::Rgb(100, 116, 139);
const WHITE: Color = Color::Rgb(241, 245, 249);
const SEL_BG: Color = Color::Rgb(23, 37, 64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Search,
    Benchmark,
}

/// Interactive Pure-Rust Terminal UI state for Veloq.
pub struct TuiApp {
    index: VeloqIndex,
    stats: IndexStats,
    pub query: String,
    pub mode: SearchMode,
    pub alpha: f32,
    pub top_k: usize,
    pub hits: Vec<SearchHit>,
    pub took_ms: f64,
    pub selected: usize,
    pub tab: ActiveTab,
    pub bench_report: Option<BenchReport>,
    pub status_msg: String,
}

impl TuiApp {
    pub fn new(index: VeloqIndex, initial_query: Option<String>) -> Self {
        let stats = index.stats();
        let query = initial_query.unwrap_or_else(|| "HNSW multi-layer proximity graph".to_string());
        let mut app = Self {
            index,
            stats,
            query,
            mode: SearchMode::Hybrid,
            alpha: 0.55,
            top_k: 10,
            hits: Vec::new(),
            took_ms: 0.0,
            selected: 0,
            tab: ActiveTab::Search,
            bench_report: None,
            status_msg: "Ready — type to search in real time".to_string(),
        };
        app.refresh_search();
        app
    }

    pub fn refresh_search(&mut self) {
        let q = self.query.trim();
        if q.is_empty() {
            self.hits.clear();
            self.took_ms = 0.0;
            self.selected = 0;
            return;
        }

        let req = SearchRequest {
            query: Some(q.to_string()),
            vector: None,
            top_k: self.top_k,
            mode: self.mode,
            ef_search: None,
            rrf_k: 60.0,
            alpha: self.alpha,
            tag: None,
            source_prefix: None,
        };

        match self.index.search(&req) {
            Ok(resp) => {
                self.took_ms = resp.took_ms;
                self.hits = resp.hits;
                if self.selected >= self.hits.len() {
                    self.selected = 0;
                }
                self.status_msg = format!(
                    "{} hits across {} docs in {:.2} ms",
                    self.hits.len(),
                    resp.total_docs,
                    resp.took_ms
                );
            }
            Err(e) => {
                self.status_msg = format!("Search error: {e}");
            }
        }
    }

    pub fn cycle_mode(&mut self) {
        self.mode = match self.mode {
            SearchMode::Hybrid => SearchMode::Vector,
            SearchMode::Vector => SearchMode::Exact,
            SearchMode::Exact => SearchMode::Bm25,
            SearchMode::Bm25 => SearchMode::Hybrid,
        };
        self.refresh_search();
    }

    pub fn adjust_alpha(&mut self, delta: f32) {
        self.alpha = (self.alpha + delta).clamp(0.0, 1.0);
        self.refresh_search();
    }

    pub fn move_selection(&mut self, delta: isize) {
        if self.hits.is_empty() {
            self.selected = 0;
            return;
        }
        let len = self.hits.len() as isize;
        self.selected = (self.selected as isize + delta).rem_euclid(len) as usize;
    }

    pub fn run_live_benchmark(&mut self) {
        self.status_msg = "Running 5,000 x 128d HNSW benchmark in Rust...".to_string();
        let params = BenchParams {
            num_vectors: 5_000,
            dim: 128,
            num_queries: 150,
            top_k: 10,
            m: 16,
            ef_construction: 100,
        };
        match run_benchmark(&params) {
            Ok(rep) => {
                self.status_msg = format!(
                    "Benchmark finished: built {} vectors in {:.0} ms",
                    rep.num_vectors, rep.build_time_ms
                );
                self.bench_report = Some(rep);
            }
            Err(e) => {
                self.status_msg = format!("Benchmark error: {e}");
            }
        }
    }

    /// Render the entire Veloq TUI into a Ratatui `Frame`.
    pub fn draw(&self, f: &mut Frame) {
        let root = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3), // Header & stats bar
                Constraint::Min(10),   // Main workspace
                Constraint::Length(3), // Keybindings & status bar
            ])
            .split(f.area());

        self.draw_header(f, root[0]);
        match self.tab {
            ActiveTab::Search => self.draw_search_workspace(f, root[1]),
            ActiveTab::Benchmark => self.draw_benchmark_workspace(f, root[1]),
        }
        self.draw_footer(f, root[2]);
    }

    fn draw_header(&self, f: &mut Frame, area: Rect) {
        let mode_label = format!(" {} ", self.mode.as_str().to_uppercase());
        let tab_search_style = if self.tab == ActiveTab::Search {
            Style::default().fg(ORANGE).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(DIM)
        };
        let tab_bench_style = if self.tab == ActiveTab::Benchmark {
            Style::default().fg(CYAN).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(DIM)
        };

        let header = Line::from(vec![
            Span::styled(
                " VELOQ ",
                Style::default()
                    .fg(Color::Black)
                    .bg(ORANGE)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" v{} ", env!("CARGO_PKG_VERSION")),
                Style::default().fg(MUTED),
            ),
            Span::styled(" | ", Style::default().fg(DIM)),
            Span::styled("[F1] Search", tab_search_style),
            Span::styled("  ", Style::default()),
            Span::styled("[F2] Benchmark", tab_bench_style),
            Span::styled(" | ", Style::default().fg(DIM)),
            Span::styled(
                format!(
                    "Docs: {}  Dim: {}d  Layers: {}  BM25: {} terms",
                    self.stats.active_docs,
                    self.stats.dim,
                    self.stats.hnsw_layers,
                    self.stats.bm25_vocab_size
                ),
                Style::default().fg(WHITE),
            ),
            Span::styled(" | ", Style::default().fg(DIM)),
            Span::styled(
                mode_label,
                Style::default()
                    .fg(Color::Black)
                    .bg(CYAN)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("  {:.2} ms", self.took_ms),
                Style::default().fg(GREEN).add_modifier(Modifier::BOLD),
            ),
        ]);

        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(CYAN))
            .title(Span::styled(
                " Hybrid Vector + BM25 Search Engine ",
                Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
            ));
        f.render_widget(Paragraph::new(header).block(block), area);
    }

    fn draw_search_workspace(&self, f: &mut Frame, area: Rect) {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(3), Constraint::Min(6)])
            .split(area);

        // Search input bar
        let input_line = Line::from(vec![
            Span::styled(
                " > ",
                Style::default().fg(ORANGE).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                &self.query,
                Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
            ),
            Span::styled("_", Style::default().fg(CYAN)),
            Span::styled(
                format!("    [alpha={:.2} | top_k={}]", self.alpha, self.top_k),
                Style::default().fg(DIM),
            ),
        ]);
        let input_block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(ORANGE))
            .title(Span::styled(
                " Search Query (live as you type) ",
                Style::default().fg(ORANGE).add_modifier(Modifier::BOLD),
            ));
        f.render_widget(Paragraph::new(input_line).block(input_block), rows[0]);

        // Split pane: Left = ranked hits list, Right = selected document inspector + score bars
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
            .split(rows[1]);

        self.draw_hits_list(f, panes[0]);
        self.draw_detail_pane(f, panes[1]);
    }

    fn draw_hits_list(&self, f: &mut Frame, area: Rect) {
        let items: Vec<ListItem> = if self.hits.is_empty() {
            vec![ListItem::new(Line::from(Span::styled(
                "  No matching documents. Start typing a query above...",
                Style::default().fg(DIM),
            )))]
        } else {
            self.hits
                .iter()
                .enumerate()
                .map(|(i, h)| {
                    let vec_str = h
                        .vector_score
                        .map(|s| format!("Vec:{s:.2}(#{})", h.vector_rank.unwrap_or(0)))
                        .unwrap_or_default();
                    let bm_str = h
                        .bm25_score
                        .map(|s| format!("BM25:{s:.1}(#{})", h.bm25_rank.unwrap_or(0)))
                        .unwrap_or_default();

                    ListItem::new(vec![
                        Line::from(vec![
                            Span::styled(
                                format!("#{:<2} ", i + 1),
                                Style::default().fg(ORANGE).add_modifier(Modifier::BOLD),
                            ),
                            Span::styled(
                                &h.title,
                                Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
                            ),
                        ]),
                        Line::from(vec![
                            Span::styled(format!("    {} ", h.source), Style::default().fg(CYAN)),
                            Span::styled(
                                format!("| score={:.4} {vec_str} {bm_str}", h.score),
                                Style::default().fg(MUTED),
                            ),
                        ]),
                    ])
                })
                .collect()
        };

        let mut list_state = ListState::default();
        if !self.hits.is_empty() {
            list_state.select(Some(self.selected));
        }

        let list = List::new(items)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(DIM))
                    .title(Span::styled(
                        format!(" Ranked Results ({}) ", self.hits.len()),
                        Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
                    )),
            )
            .highlight_style(Style::default().bg(SEL_BG).add_modifier(Modifier::BOLD))
            .highlight_symbol("> ");

        f.render_stateful_widget(list, area, &mut list_state);
    }

    fn draw_detail_pane(&self, f: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(DIM))
            .title(Span::styled(
                " Document Preview & Score Breakdown ",
                Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
            ));

        let Some(hit) = self.hits.get(self.selected) else {
            f.render_widget(
                Paragraph::new("Select a search result to inspect full content and scores.")
                    .style(Style::default().fg(DIM))
                    .block(block),
                area,
            );
            return;
        };

        let inner = block.inner(area);
        f.render_widget(block, area);

        let sections = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(4), // Title, source, tags
                Constraint::Length(2), // Vector gauge
                Constraint::Length(2), // BM25 gauge
                Constraint::Min(4),    // Full document content
            ])
            .split(inner);

        let meta_lines = vec![
            Line::from(Span::styled(
                &hit.title,
                Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
            )),
            Line::from(vec![
                Span::styled("Source: ", Style::default().fg(DIM)),
                Span::styled(&hit.source, Style::default().fg(CYAN)),
                Span::styled("   ID: ", Style::default().fg(DIM)),
                Span::styled(&hit.id, Style::default().fg(MUTED)),
            ]),
            Line::from(vec![
                Span::styled("Tags:   ", Style::default().fg(DIM)),
                Span::styled(
                    if hit.tags.is_empty() {
                        "none".to_string()
                    } else {
                        hit.tags.join("  •  ")
                    },
                    Style::default().fg(VIOLET),
                ),
            ]),
        ];
        f.render_widget(Paragraph::new(meta_lines), sections[0]);

        let vec_ratio = hit.vector_score.unwrap_or(0.0).clamp(0.0, 1.0) as f64;
        let vec_label = match hit.vector_score {
            Some(v) => format!(
                "HNSW Vector Cosine: {v:.3} (rank #{})",
                hit.vector_rank.unwrap_or(0)
            ),
            None => "HNSW Vector: n/a".to_string(),
        };
        let vec_gauge = Gauge::default()
            .gauge_style(Style::default().fg(CYAN).bg(Color::Rgb(20, 30, 48)))
            .ratio(vec_ratio)
            .label(Span::styled(vec_label, Style::default().fg(WHITE)));
        f.render_widget(vec_gauge, sections[1]);

        let bm_raw = hit.bm25_score.unwrap_or(0.0);
        let bm_ratio = (bm_raw / 15.0).clamp(0.0, 1.0) as f64;
        let bm_label = match hit.bm25_score {
            Some(b) => format!(
                "Okapi BM25 Score:   {b:.2} (rank #{})",
                hit.bm25_rank.unwrap_or(0)
            ),
            None => "Okapi BM25: n/a".to_string(),
        };
        let bm_gauge = Gauge::default()
            .gauge_style(Style::default().fg(ORANGE).bg(Color::Rgb(20, 30, 48)))
            .ratio(bm_ratio)
            .label(Span::styled(bm_label, Style::default().fg(WHITE)));
        f.render_widget(bm_gauge, sections[2]);

        let body = Paragraph::new(hit.content.as_str())
            .style(Style::default().fg(Color::Rgb(203, 213, 225)))
            .wrap(Wrap { trim: true })
            .block(
                Block::default()
                    .borders(Borders::TOP)
                    .border_style(Style::default().fg(DIM))
                    .title(Span::styled(
                        format!(" Full Text (Final Score: {:.4}) ", hit.score),
                        Style::default().fg(GREEN).add_modifier(Modifier::BOLD),
                    )),
            );
        f.render_widget(body, sections[3]);
    }

    fn draw_benchmark_workspace(&self, f: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(CYAN))
            .title(Span::styled(
                " Live HNSW vs Exact Brute-Force Benchmark (Press 'r' to re-run) ",
                Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
            ));

        let Some(rep) = &self.bench_report else {
            f.render_widget(
                Paragraph::new(
                    "\n  Press 'r' (or Enter) to run a live 5,000 x 128d HNSW Benchmark.\n  Compares Exact Brute-Force vs HNSW (ef=16..128) + Rayon Multi-Core Batch QPS.",
                )
                .style(Style::default().fg(MUTED))
                .block(block),
                area,
            );
            return;
        };

        let inner = block.inner(area);
        f.render_widget(block, area);

        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(3), Constraint::Min(6)])
            .split(inner);

        let summary = Line::from(vec![
            Span::styled(" Dataset: ", Style::default().fg(DIM)),
            Span::styled(
                format!("{} x {}d", rep.num_vectors, rep.dim),
                Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
            ),
            Span::styled("   Build Time: ", Style::default().fg(DIM)),
            Span::styled(
                format!(
                    "{:.1} ms ({:.0} vec/s)",
                    rep.build_time_ms, rep.build_vectors_per_sec
                ),
                Style::default().fg(GREEN).add_modifier(Modifier::BOLD),
            ),
            Span::styled("   HNSW Layers: ", Style::default().fg(DIM)),
            Span::styled(
                format!(
                    "{} (avg L0 deg {:.1})",
                    rep.hnsw_layers, rep.avg_layer0_degree
                ),
                Style::default().fg(CYAN),
            ),
        ]);
        f.render_widget(Paragraph::new(summary), parts[0]);

        let max_qps = rep.rows.iter().map(|r| r.qps).fold(1.0f64, f64::max);
        let header = Row::new(vec![
            Cell::from("ENGINE"),
            Cell::from(format!("RECALL@{}", rep.top_k)),
            Cell::from("AVG (ms)"),
            Cell::from("P99 (ms)"),
            Cell::from("QPS"),
            Cell::from("SPEEDUP"),
            Cell::from("THROUGHPUT"),
        ])
        .style(Style::default().fg(ORANGE).add_modifier(Modifier::BOLD));

        let rows: Vec<Row> = rep
            .rows
            .iter()
            .map(|r| {
                let bars = ((r.qps / max_qps) * 18.0).round() as usize;
                let bar_str = format!(
                    "{}{}",
                    "█".repeat(bars),
                    "░".repeat(18usize.saturating_sub(bars))
                );
                let sp_style = if r.speedup_vs_exact >= 2.0 {
                    Style::default().fg(GREEN).add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(MUTED)
                };
                Row::new(vec![
                    Cell::from(r.engine.clone()).style(Style::default().fg(WHITE)),
                    Cell::from(format!("{:.1}%", r.recall_at_k * 100.0))
                        .style(Style::default().fg(GREEN)),
                    Cell::from(format!("{:.3}", r.avg_latency_ms))
                        .style(Style::default().fg(MUTED)),
                    Cell::from(format!("{:.3}", r.p99_latency_ms))
                        .style(Style::default().fg(MUTED)),
                    Cell::from(format!("{:.0}", r.qps)).style(Style::default().fg(CYAN)),
                    Cell::from(format!("{:.2}x", r.speedup_vs_exact)).style(sp_style),
                    Cell::from(bar_str).style(Style::default().fg(CYAN)),
                ])
            })
            .collect();

        let table = Table::new(
            rows,
            [
                Constraint::Length(22),
                Constraint::Length(11),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Min(20),
            ],
        )
        .header(header)
        .column_spacing(1);

        f.render_widget(table, parts[1]);
    }

    fn draw_footer(&self, f: &mut Frame, area: Rect) {
        let keys = Line::from(vec![
            Span::styled(" Tab ", Style::default().fg(Color::Black).bg(ORANGE)),
            Span::styled(" Mode  ", Style::default().fg(MUTED)),
            Span::styled(" ↑/↓ ", Style::default().fg(Color::Black).bg(CYAN)),
            Span::styled(" Select  ", Style::default().fg(MUTED)),
            Span::styled(" [/] ", Style::default().fg(Color::Black).bg(VIOLET)),
            Span::styled(" Alpha  ", Style::default().fg(MUTED)),
            Span::styled(" F1/F2 ", Style::default().fg(Color::Black).bg(GREEN)),
            Span::styled(" Search/Bench  ", Style::default().fg(MUTED)),
            Span::styled(" Esc ", Style::default().fg(Color::Black).bg(MUTED)),
            Span::styled(" Quit   |  ", Style::default().fg(MUTED)),
            Span::styled(&self.status_msg, Style::default().fg(WHITE)),
        ]);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(DIM));
        f.render_widget(Paragraph::new(keys).block(block), area);
    }
}

/// Launch the full-screen Pure-Rust interactive Terminal UI.
pub fn run_tui(index: VeloqIndex, initial_query: Option<String>) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = TuiApp::new(index, initial_query);
    let run_result = event_loop(&mut terminal, &mut app);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    run_result
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp,
) -> Result<()> {
    loop {
        terminal.draw(|f| app.draw(f))?;

        if event::poll(Duration::from_millis(80))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }

                // Global shortcuts
                if key.code == KeyCode::Esc
                    || (key.code == KeyCode::Char('c')
                        && key.modifiers.contains(KeyModifiers::CONTROL))
                {
                    return Ok(());
                }

                match key.code {
                    KeyCode::F(1) => {
                        app.tab = ActiveTab::Search;
                    }
                    KeyCode::F(2) => {
                        app.tab = ActiveTab::Benchmark;
                        if app.bench_report.is_none() {
                            terminal.draw(|f| app.draw(f))?;
                            app.run_live_benchmark();
                        }
                    }
                    KeyCode::Tab => {
                        if app.tab == ActiveTab::Search {
                            app.cycle_mode();
                        }
                    }
                    KeyCode::Up => {
                        if app.tab == ActiveTab::Search {
                            app.move_selection(-1);
                        }
                    }
                    KeyCode::Down => {
                        if app.tab == ActiveTab::Search {
                            app.move_selection(1);
                        }
                    }
                    KeyCode::Char('[') => {
                        if app.tab == ActiveTab::Search {
                            app.adjust_alpha(-0.05);
                        }
                    }
                    KeyCode::Char(']') => {
                        if app.tab == ActiveTab::Search {
                            app.adjust_alpha(0.05);
                        }
                    }
                    KeyCode::Backspace => {
                        if app.tab == ActiveTab::Search {
                            app.query.pop();
                            app.refresh_search();
                        }
                    }
                    KeyCode::Enter => {
                        if app.tab == ActiveTab::Benchmark {
                            app.run_live_benchmark();
                        } else {
                            app.refresh_search();
                        }
                    }
                    KeyCode::Char('r') if app.tab == ActiveTab::Benchmark => {
                        app.run_live_benchmark();
                    }
                    KeyCode::Char('q') if app.tab == ActiveTab::Benchmark => {
                        return Ok(());
                    }
                    KeyCode::Char(c) if app.tab == ActiveTab::Search => {
                        app.query.push(c);
                        app.refresh_search();
                    }
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo::build_demo_index;
    use ratatui::backend::TestBackend;

    #[test]
    fn test_tui_renders_search_and_benchmark_cleanly() {
        let idx = build_demo_index().unwrap();
        let mut app = TuiApp::new(idx, Some("HNSW multi-layer graph".into()));
        let backend = TestBackend::new(120, 34);
        let mut terminal = Terminal::new(backend).unwrap();

        terminal.draw(|f| app.draw(f)).unwrap();
        let buf = terminal.backend().buffer();
        let rendered: String = buf.content().iter().map(|c| c.symbol()).collect();
        assert!(rendered.contains("VELOQ"));
        assert!(rendered.contains("HNSW"));

        app.tab = ActiveTab::Benchmark;
        terminal.draw(|f| app.draw(f)).unwrap();
    }
}
