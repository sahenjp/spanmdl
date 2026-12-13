//! Zero-dependency calendar grounding for relative date mentions.
//!
//! This module deliberately uses only character classes, byte positions, and
//! civil-date arithmetic. It does not use regexes, embeddings, locale tables,
//! or an external model; every annotation is deterministic and preserves the
//! original mention verbatim while appending a bracketed grounding after it.

type CivilDate = (i32, u32, u32);
type WeekdaySelector = fn(CivilDate, i64) -> CivilDate;

const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn valid_date(year: i32, month: u32, day: u32) -> bool {
    (1..=12).contains(&month) && day >= 1 && day <= days_in_month(year, month)
}

/// Days since the Unix epoch using Howard Hinnant's civil calendar algorithm.
fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let mut y = i64::from(year);
    if month <= 2 {
        y -= 1;
    }
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (i64::from(month) + 9).rem_euclid(12);
    let doy = (153 * mp + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Inverse of `days_from_civil`.
fn civil_from_days(days: i64) -> (i32, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }
    (year as i32, month as u32, day as u32)
}

fn add_days(date: (i32, u32, u32), delta: i64) -> (i32, u32, u32) {
    civil_from_days(days_from_civil(date.0, date.1, date.2) + delta)
}

fn add_months(date: (i32, u32, u32), delta: i32) -> (i32, u32, u32) {
    let zero_based = i64::from(date.0) * 12 + i64::from(date.1) - 1 + i64::from(delta);
    let year = zero_based.div_euclid(12) as i32;
    let month = zero_based.rem_euclid(12) as u32 + 1;
    let day = date.2.min(days_in_month(year, month));
    (year, month, day)
}

fn month_name(month: u32) -> &'static str {
    MONTH_NAMES[(month.saturating_sub(1) as usize).min(11)]
}

fn format_en_date(date: (i32, u32, u32)) -> String {
    format!("{} {} {}", date.2, month_name(date.1), date.0)
}

fn format_en_month(date: (i32, u32, u32)) -> String {
    format!("{} {}", month_name(date.1), date.0)
}

fn format_iso_date(date: (i32, u32, u32)) -> String {
    format!("{:04}-{:02}-{:02}", date.0, date.1, date.2)
}

fn format_iso_month(date: (i32, u32, u32)) -> String {
    format!("{:04}-{:02}", date.0, date.1)
}

fn month_number(word: &str) -> Option<u32> {
    const MONTHS: [(&str, u32); 16] = [
        ("january", 1),
        ("jan", 1),
        ("february", 2),
        ("feb", 2),
        ("march", 3),
        ("mar", 3),
        ("april", 4),
        ("apr", 4),
        ("may", 5),
        ("june", 6),
        ("jun", 6),
        ("july", 7),
        ("jul", 7),
        ("august", 8),
        ("aug", 8),
        ("september", 9),
    ];
    if let Some((_, month)) = MONTHS
        .iter()
        .find(|(name, _)| word.eq_ignore_ascii_case(name))
    {
        return Some(*month);
    }
    if word.eq_ignore_ascii_case("sep") || word.eq_ignore_ascii_case("sept") {
        Some(9)
    } else if word.eq_ignore_ascii_case("october") || word.eq_ignore_ascii_case("oct") {
        Some(10)
    } else if word.eq_ignore_ascii_case("november") || word.eq_ignore_ascii_case("nov") {
        Some(11)
    } else if word.eq_ignore_ascii_case("december") || word.eq_ignore_ascii_case("dec") {
        Some(12)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
struct NumericRun {
    value: u32,
    start: usize,
    end: usize,
    digits: usize,
}

fn numeric_runs(text: &str) -> Vec<NumericRun> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (index, c) in text.char_indices() {
        if c.is_ascii_digit() {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            let slice = &text[begin..index];
            if let Ok(value) = slice.parse::<u32>() {
                runs.push(NumericRun {
                    value,
                    start: begin,
                    end: index,
                    digits: slice.len(),
                });
            }
        }
    }
    if let Some(begin) = start {
        let slice = &text[begin..];
        if let Ok(value) = slice.parse::<u32>() {
            runs.push(NumericRun {
                value,
                start: begin,
                end: text.len(),
                digits: slice.len(),
            });
        }
    }
    runs
}

fn ascii_alpha_words(text: &str) -> Vec<(usize, usize)> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (index, c) in text.char_indices() {
        if c.is_ascii_alphabetic() {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            words.push((begin, index));
        }
    }
    if let Some(begin) = start {
        words.push((begin, text.len()));
    }
    words
}

fn only_space(text: &str) -> bool {
    text.chars().all(char::is_whitespace)
}

fn only_space_or_comma(text: &str) -> bool {
    text.chars()
        .all(|c| c.is_whitespace() || c == ',' || c == '，')
}

fn numeric_before(runs: &[NumericRun], text: &str, end: usize) -> Option<NumericRun> {
    runs.iter()
        .copied()
        .find(|run| run.end < end && run.end <= text.len() && only_space(&text[run.end..end]))
}

fn numeric_after(
    runs: &[NumericRun],
    text: &str,
    start: usize,
    allow_comma: bool,
) -> Option<NumericRun> {
    runs.iter().copied().find(|run| {
        run.start > start
            && run.start <= text.len()
            && if allow_comma {
                only_space_or_comma(&text[start..run.start])
            } else {
                only_space(&text[start..run.start])
            }
    })
}

fn parse_numeric_date(text: &str, runs: &[NumericRun]) -> Option<(i32, u32, u32)> {
    for window in runs.windows(3) {
        let [year, month, day] = [window[0], window[1], window[2]];
        if year.digits == 4 {
            let first = &text[year.end..month.start];
            let second = &text[month.end..day.start];
            let iso = (first == "-" && second == "-") || (first == "/" && second == "/");
            let japanese = first == "年" && second == "月" && text[day.end..].starts_with('日');
            if (iso || japanese)
                && month.digits <= 2
                && day.digits <= 2
                && valid_date(year.value as i32, month.value, day.value)
            {
                return Some((year.value as i32, month.value, day.value));
            }
        }
    }
    None
}

fn parse_month_name_date(text: &str, runs: &[NumericRun]) -> Option<(i32, u32, u32)> {
    for (start, end) in ascii_alpha_words(text) {
        let Some(month) = month_number(&text[start..end]) else {
            continue;
        };

        // Day-first: `8 May, 2023` (possibly after a time/of-epoch prefix).
        if let Some(day) = numeric_before(runs, text, start) {
            if day.digits <= 2 {
                if let Some(year) = numeric_after(runs, text, end, true) {
                    if year.digits == 4 && valid_date(year.value as i32, month, day.value) {
                        return Some((year.value as i32, month, day.value));
                    }
                }
            }
        }

        // Month-first: `May 8, 2023`.
        if let Some(day) = numeric_after(runs, text, end, false) {
            if day.digits <= 2 {
                if let Some(year) = numeric_after(runs, text, day.end, true) {
                    if year.digits == 4 && valid_date(year.value as i32, month, day.value) {
                        return Some((year.value as i32, month, day.value));
                    }
                }
            }
        }
    }
    None
}

/// Parse a `(year, month, day)` triple from the timestamp spellings used by
/// dialogue corpora. Supported shapes include `1:56 pm on 8 May, 2023`,
/// `8 May 2023`, `May 8, 2023`, `2023-05-08`, `2023/05/08`, and
/// `2023年5月8日`.
pub fn parse_timestamp_label(label: &str) -> Option<(i32, u32, u32)> {
    let runs = numeric_runs(label);
    parse_numeric_date(label, &runs).or_else(|| parse_month_name_date(label, &runs))
}

fn weekday_index(date: (i32, u32, u32)) -> i64 {
    // 1970-01-01 was Thursday; use Sunday=0.
    (days_from_civil(date.0, date.1, date.2) + 4).rem_euclid(7)
}

fn previous_weekday(date: (i32, u32, u32), target: i64) -> (i32, u32, u32) {
    let current = weekday_index(date);
    let mut delta = (current - target).rem_euclid(7);
    if delta == 0 {
        delta = 7;
    }
    add_days(date, -delta)
}

fn next_weekday(date: (i32, u32, u32), target: i64) -> (i32, u32, u32) {
    let current = weekday_index(date);
    let mut delta = (target - current).rem_euclid(7);
    if delta == 0 {
        delta = 7;
    }
    add_days(date, delta)
}

fn push_weekday_terms(
    terms: &mut Vec<(String, String, bool)>,
    date: (i32, u32, u32),
    prefix: &str,
    select: WeekdaySelector,
) {
    for (weekday, name) in [
        (0, "sunday"),
        (1, "monday"),
        (2, "tuesday"),
        (3, "wednesday"),
        (4, "thursday"),
        (5, "friday"),
        (6, "saturday"),
    ] {
        let grounded = select(date, weekday);
        terms.push((format!("{prefix} {name}"), format_en_date(grounded), true));
    }
}

fn season_term(date: (i32, u32, u32), direction: i32, season: &str) -> String {
    let year = date.0 + direction;
    let canonical = match season {
        "spring" => "Spring",
        "summer" => "Summer",
        "autumn" | "fall" => "Autumn",
        _ => "Winter",
    };
    format!("{canonical} {year}")
}

fn relative_terms(date: (i32, u32, u32)) -> Vec<(String, String, bool)> {
    let today = format_en_date(date);
    let mut terms = vec![
        (
            "the day before yesterday".to_owned(),
            format_en_date(add_days(date, -2)),
            true,
        ),
        (
            "day before yesterday".to_owned(),
            format_en_date(add_days(date, -2)),
            true,
        ),
        (
            "yesterday".to_owned(),
            format_en_date(add_days(date, -1)),
            true,
        ),
        ("today".to_owned(), today.clone(), true),
        ("this morning".to_owned(), today.clone(), true),
        ("this afternoon".to_owned(), today.clone(), true),
        ("this evening".to_owned(), today.clone(), true),
        ("tonight".to_owned(), today.clone(), true),
        (
            "tomorrow night".to_owned(),
            format_en_date(add_days(date, 1)),
            true,
        ),
        (
            "tomorrow".to_owned(),
            format_en_date(add_days(date, 1)),
            true,
        ),
        (
            "last night".to_owned(),
            format_en_date(add_days(date, -1)),
            true,
        ),
        (
            "last week".to_owned(),
            format!("week before {}", format_en_date(date)),
            true,
        ),
        (
            "next week".to_owned(),
            format!("week after {}", format_en_date(date)),
            true,
        ),
        (
            "this week".to_owned(),
            format!("week of {}", format_en_date(date)),
            true,
        ),
        (
            "last month".to_owned(),
            format_en_month(add_months(date, -1)),
            true,
        ),
        (
            "next month".to_owned(),
            format_en_month(add_months(date, 1)),
            true,
        ),
        ("this month".to_owned(), format_en_month(date), true),
        ("last year".to_owned(), (date.0 - 1).to_string(), true),
        ("next year".to_owned(), (date.0 + 1).to_string(), true),
        ("this year".to_owned(), date.0.to_string(), true),
        (
            "昨日".to_owned(),
            format_iso_date(add_days(date, -1)),
            false,
        ),
        (
            "一昨日".to_owned(),
            format_iso_date(add_days(date, -2)),
            false,
        ),
        ("今日".to_owned(), format_iso_date(date), false),
        ("明日".to_owned(), format_iso_date(add_days(date, 1)), false),
        (
            "明後日".to_owned(),
            format_iso_date(add_days(date, 2)),
            false,
        ),
        (
            "先月".to_owned(),
            format_iso_month(add_months(date, -1)),
            false,
        ),
        (
            "来月".to_owned(),
            format_iso_month(add_months(date, 1)),
            false,
        ),
        (
            "先週".to_owned(),
            format!("week before {}", format_iso_date(date)),
            false,
        ),
        (
            "来週".to_owned(),
            format!("week after {}", format_iso_date(date)),
            false,
        ),
        ("去年".to_owned(), (date.0 - 1).to_string(), false),
        ("昨年".to_owned(), (date.0 - 1).to_string(), false),
        ("来年".to_owned(), (date.0 + 1).to_string(), false),
        ("今年".to_owned(), date.0.to_string(), false),
    ];
    for direction in [-1, 1] {
        let prefix = if direction < 0 { "last" } else { "next" };
        for season in ["spring", "summer", "autumn", "fall", "winter"] {
            terms.push((
                format!("{prefix} {season}"),
                season_term(date, direction, season),
                true,
            ));
        }
    }
    push_weekday_terms(&mut terms, date, "last", previous_weekday);
    push_weekday_terms(&mut terms, date, "next", next_weekday);
    terms.sort_by(|left, right| {
        right
            .0
            .len()
            .cmp(&left.0.len())
            .then_with(|| left.0.cmp(&right.0))
    });
    terms
}

fn boundary_before(text: &str, position: usize, ascii: bool) -> bool {
    if position == 0 {
        return true;
    }
    let Some(previous) = text[..position].chars().next_back() else {
        return true;
    };
    if ascii {
        !(previous.is_alphanumeric() || previous == '_')
    } else {
        !(previous.is_ascii_alphanumeric() || previous == '_')
    }
}

fn boundary_after(text: &str, position: usize, ascii: bool) -> bool {
    if position >= text.len() {
        return true;
    }
    let Some(next) = text[position..].chars().next() else {
        return true;
    };
    if ascii {
        !(next.is_alphanumeric() || next == '_')
    } else {
        !(next.is_ascii_alphanumeric() || next == '_')
    }
}

fn phrase_at<'a>(
    text: &str,
    position: usize,
    terms: &'a [(String, String, bool)],
) -> Option<(usize, &'a str)> {
    for (phrase, annotation, ascii) in terms {
        if !boundary_before(text, position, *ascii) {
            continue;
        }
        let matched = if *ascii {
            text.get(position..position + phrase.len())
                .is_some_and(|candidate| candidate.eq_ignore_ascii_case(phrase))
        } else {
            text.get(position..)
                .is_some_and(|tail| tail.starts_with(phrase.as_str()))
        };
        if matched {
            let end = position + phrase.len();
            if boundary_after(text, end, *ascii) {
                return Some((end, annotation));
            }
        }
    }
    None
}

fn ascii_token(text: &str, position: usize) -> Option<(String, usize)> {
    let mut end = position;
    for (offset, c) in text.get(position..)?.char_indices() {
        if c.is_ascii_alphanumeric() {
            end = position + offset + c.len_utf8();
        } else {
            break;
        }
    }
    if end == position {
        return None;
    }
    Some((text[position..end].to_ascii_lowercase(), end))
}

fn skip_space(text: &str, mut position: usize) -> usize {
    while text
        .get(position..)
        .and_then(|tail| tail.chars().next())
        .is_some_and(char::is_whitespace)
    {
        position += text[position..].chars().next().map_or(0, char::len_utf8);
    }
    position
}

fn number_word(token: &str) -> Option<i64> {
    match token {
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        "twenty" => Some(20),
        _ => token.parse::<i64>().ok().filter(|value| *value > 0),
    }
}

fn duration_unit(token: &str) -> Option<(&'static str, &'static str)> {
    match token {
        "day" | "days" => Some(("day", "days")),
        "week" | "weeks" => Some(("week", "weeks")),
        "month" | "months" => Some(("month", "months")),
        "year" | "years" => Some(("year", "years")),
        _ => None,
    }
}

fn exact_duration_grounding(date: (i32, u32, u32), quantity: i64, unit: &str) -> Option<String> {
    match unit {
        "day" => Some(format_en_date(add_days(date, -quantity))),
        "week" => Some(format_en_date(add_days(date, -quantity * 7))),
        "month" => {
            let shifted = add_months(date, -i32::try_from(quantity).ok()?);
            Some(format_en_month(shifted))
        }
        "year" => {
            let shifted = add_months(date, -i32::try_from(quantity.checked_mul(12)?).ok()?);
            Some(shifted.0.to_string())
        }
        _ => None,
    }
}

fn duration_ago_at(text: &str, position: usize, date: (i32, u32, u32)) -> Option<(usize, String)> {
    if !boundary_before(text, position, true) {
        return None;
    }
    let (first, mut cursor) = ascii_token(text, position)?;
    let mut exact_quantity = number_word(&first);
    let mut vague: Option<String> = None;
    if matches!(first.as_str(), "a" | "an") {
        cursor = skip_space(text, cursor);
        let (second, second_end) = ascii_token(text, cursor)?;
        if second == "few" || second == "couple" {
            vague = Some(if second == "few" {
                "a few".to_owned()
            } else {
                "a couple of".to_owned()
            });
            cursor = skip_space(text, second_end);
            if second == "couple" {
                if let Some((of, of_end)) = ascii_token(text, cursor) {
                    if of == "of" {
                        cursor = skip_space(text, of_end);
                    }
                }
            }
        } else {
            exact_quantity = Some(1);
            cursor = position + first.len();
        }
    }

    cursor = skip_space(text, cursor);
    let (unit_token, unit_end) = ascii_token(text, cursor)?;
    let (unit, plural) = duration_unit(&unit_token)?;
    cursor = skip_space(text, unit_end);
    let (ago, end) = ascii_token(text, cursor)?;
    if ago != "ago" || !boundary_after(text, end, true) {
        return None;
    }

    let annotation = if let Some(quantity) = exact_quantity {
        exact_duration_grounding(date, quantity, unit)?
    } else {
        let quantifier = vague?;
        format!("{} {} before {}", quantifier, plural, format_en_date(date))
    };
    Some((end, annotation))
}

/// Append bracketed calendar groundings to relative date mentions without
/// altering the mentions themselves. Matching is case-insensitive for English
/// phrases and happens at word boundaries; Japanese terms use direct matching
/// because Japanese text is not whitespace-delimited. If the timestamp label
/// cannot be parsed, the input is returned unchanged.
pub fn annotate_relative_dates(text: &str, timestamp_label: Option<&str>) -> String {
    let Some(label) = timestamp_label else {
        return text.to_owned();
    };
    let Some(date) = parse_timestamp_label(label) else {
        return text.to_owned();
    };
    let terms = relative_terms(date);
    let mut out = String::with_capacity(text.len() + 64);
    let mut cursor = 0usize;
    while cursor < text.len() {
        let replacement = phrase_at(text, cursor, &terms)
            .map(|(end, annotation)| (end, annotation.to_owned()))
            .or_else(|| duration_ago_at(text, cursor, date));
        if let Some((end, annotation)) = replacement {
            out.push_str(&text[cursor..end]);
            out.push_str(" [");
            out.push_str(&annotation);
            out.push(']');
            cursor = end;
            continue;
        }
        let c = text[cursor..].chars().next().expect("cursor in bounds");
        out.push(c);
        cursor += c.len_utf8();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_timestamp_shapes() {
        for (label, expected) in [
            ("1:56 pm on 8 May, 2023", (2023, 5, 8)),
            ("8 May 2023", (2023, 5, 8)),
            ("8 May, 2023", (2023, 5, 8)),
            ("May 8, 2023", (2023, 5, 8)),
            ("2023-05-08", (2023, 5, 8)),
            ("2023/05/08", (2023, 5, 8)),
            ("2023年5月8日", (2023, 5, 8)),
        ] {
            assert_eq!(parse_timestamp_label(label), Some(expected), "{label}");
        }
    }

    #[test]
    fn civil_calendar_arithmetic_round_trips_leap_dates() {
        assert_eq!(add_days((2024, 2, 28), 1), (2024, 2, 29));
        assert_eq!(add_days((2024, 3, 1), -1), (2024, 2, 29));
        assert_eq!(add_months((2023, 1, 31), 1), (2023, 2, 28));
        assert_eq!(add_months((2024, 1, 31), 1), (2024, 2, 29));
    }

    #[test]
    fn annotates_required_english_relative_mentions() {
        let label = Some("1:56 pm on 8 May, 2023");
        assert_eq!(
            annotate_relative_dates("I went there yesterday.", label),
            "I went there yesterday [7 May 2023]."
        );
        assert_eq!(
            annotate_relative_dates("My school event last week was great.", label),
            "My school event last week [week before 8 May 2023] was great."
        );
        assert_eq!(
            annotate_relative_dates("We camped next summer.", label),
            "We camped next summer [Summer 2024]."
        );
        assert_eq!(
            annotate_relative_dates("LAST MONTH was busy.", label),
            "LAST MONTH [April 2023] was busy."
        );
    }

    #[test]
    fn annotates_required_japanese_relative_mentions() {
        let label = Some("2023年5月8日");
        assert_eq!(
            annotate_relative_dates("昨日、会いました。", label),
            "昨日 [2023-05-07]、会いました。"
        );
        assert_eq!(
            annotate_relative_dates("来月に行く", label),
            "来月 [2023-06]に行く"
        );
    }

    #[test]
    fn respects_ascii_word_boundaries() {
        let label = Some("8 May, 2023");
        assert_eq!(
            annotate_relative_dates("yesterdays tomorrowland today", label),
            "yesterdays tomorrowland today [8 May 2023]"
        );
    }

    #[test]
    fn grounds_weekdays_and_numeric_durations() {
        let label = Some("1:14 pm on 25 May, 2023");
        assert_eq!(
            annotate_relative_dates("I ran last Saturday.", label),
            "I ran last Saturday [20 May 2023]."
        );
        assert_eq!(
            annotate_relative_dates("I went two days ago.", label),
            "I went two days ago [23 May 2023]."
        );
        assert_eq!(
            annotate_relative_dates("I moved 3 years ago.", label),
            "I moved 3 years ago [2020]."
        );
    }

    #[test]
    fn invalid_or_missing_timestamps_leave_text_unchanged() {
        assert_eq!(
            annotate_relative_dates("yesterday", Some("not a date")),
            "yesterday"
        );
        assert_eq!(annotate_relative_dates("yesterday", None), "yesterday");
    }
}
