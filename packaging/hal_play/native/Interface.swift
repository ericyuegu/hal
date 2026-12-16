import SwiftUI

private extension View {
    // Swift 5.8 with the macOS 13.3 SDK lacks the two-argument change handler.
    func whenChanged<Value: Equatable>(_ value: Value, perform action: @escaping (Value) -> Void) -> some View {
        #if compiler(>=5.9)
        onChange(of: value) { _, next in action(next) }
        #else
        onChange(of: value, perform: action)
        #endif
    }
}

private let ink = Color(red: 13/255, green: 16/255, blue: 19/255)
private let panel = Color.white
private let wash = Color(red: 242/255, green: 244/255, blue: 245/255)
private let line = Color(red: 228/255, green: 231/255, blue: 234/255)
private let accent = Color(red: 14/255, green: 110/255, blue: 99/255)
private let muted = Color(red: 92/255, green: 100/255, blue: 108/255)

struct ActionStyle: ButtonStyle {
    var prominent = false
    @Environment(\.isEnabled) private var enabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.system(size: 13, weight: .semibold))
            .padding(.horizontal, 18).frame(height: 42)
            .foregroundColor(prominent ? .white : ink)
            .background((prominent ? accent : panel).opacity(configuration.isPressed ? 0.7 : 1))
            .clipShape(RoundedRectangle(cornerRadius: 11))
            .contentShape(RoundedRectangle(cornerRadius: 11)).opacity(enabled ? 1 : 0.35)
    }
}
struct Card<Content: View>: View {
    let title: String
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 13) {
            Text(title.uppercased()).font(.system(size: 10, weight: .semibold)).tracking(1.6).foregroundColor(muted)
            content
        }.padding(18).frame(maxWidth: .infinity, alignment: .leading)
            .background(panel).clipShape(RoundedRectangle(cornerRadius: 18))
            .overlay(RoundedRectangle(cornerRadius: 18).stroke(line, lineWidth: 1))
    }
}
struct SelectRow: View {
    let label: String
    @Binding var value: String
    let choices: [Choice]
    @State private var open = false
    @State private var query = ""
    @FocusState private var searching: Bool
    private var selected: Choice? { choices.first(where: { $0.id == value }) }
    private var filtered: [Choice] { matchingChoices(choices, query: query) }
    var body: some View {
        let selected = selected
        return VStack(alignment: .leading, spacing: 8) {
            Text(label).font(.system(size: 11, weight: .medium)).foregroundColor(muted)
            Button { query = ""; open.toggle() } label: {
                HStack {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(selected?.title ?? value).font(.system(size: 14, weight: .medium))
                        if let detail = selected?.detail { Text(detail).font(.system(size: 11)).foregroundColor(muted) }
                    }
                    Spacer()
                    Image(systemName: "chevron.down").font(.system(size: 10, weight: .semibold)).foregroundColor(muted)
                }.padding(.horizontal, 13).padding(.vertical, selected?.detail == nil ? 12 : 13)
                    .background(wash).clipShape(RoundedRectangle(cornerRadius: 9))
                    .overlay(RoundedRectangle(cornerRadius: 9).stroke(line, lineWidth: 1))
                    .contentShape(RoundedRectangle(cornerRadius: 9))
            }.buttonStyle(.plain).foregroundColor(ink).accessibilityLabel(label).accessibilityValue(selected?.title ?? value)
            .popover(isPresented: $open, arrowEdge: .bottom) {
                VStack(spacing: 6) {
                    if choices.count > 8 {
                        TextField("Search...", text: $query).textFieldStyle(.roundedBorder).focused($searching)
                            .padding(6).onAppear { searching = true }
                            .onSubmit { if let item = filtered.first { value = item.id; open = false } }
                    }
                    ScrollView {
                        LazyVStack(spacing: 2) {
                            ForEach(filtered) { item in
                                Button { value = item.id; open = false } label: {
                                    HStack(spacing: 10) {
                                        VStack(alignment: .leading, spacing: 4) {
                                            Text(item.title).font(.system(size: 13, weight: .medium))
                                            if let detail = item.detail { Text(detail).font(.system(size: 11)).foregroundColor(muted) }
                                        }
                                        Spacer()
                                        if item.id == value { Image(systemName: "checkmark").font(.system(size: 11, weight: .semibold)).foregroundColor(accent) }
                                    }.padding(11).frame(maxWidth: .infinity, alignment: .leading)
                                        .background(item.id == value ? line : .clear)
                                        .clipShape(RoundedRectangle(cornerRadius: 7)).contentShape(Rectangle())
                                }.buttonStyle(.plain)
                            }
                            if choices.count > 100 { Text("Search for a rank or exact connect code").font(.system(size: 10)).foregroundColor(muted).padding(8) }
                            if filtered.isEmpty { Text("No matches").font(.system(size: 12)).foregroundColor(muted).padding(12) }
                        }
                    }.frame(maxHeight: CGFloat(min(choices.count * (selected?.detail == nil ? 39 : 56), 280)))
                }.padding(7).frame(width: 250).preferredColorScheme(.light).onExitCommand { open = false }
            }
        }
    }
}
struct FileRow: View {
    let title: String
    let path: String
    let icon: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 12) {
                Image(systemName: icon).font(.system(size: 18, weight: .regular)).foregroundColor(muted)
                    .frame(width: 34, height: 38).background(wash).clipShape(RoundedRectangle(cornerRadius: 9))
                VStack(alignment: .leading, spacing: 5) {
                    Text(title).font(.system(size: 12, weight: .semibold)).foregroundColor(ink)
                    Text(path.isEmpty ? (icon == "macwindow" ? "Select the app" : "ISO, CISO or GCM") : URL(fileURLWithPath: path).lastPathComponent)
                        .font(.system(size: 11)).foregroundColor(path.isEmpty ? accent : muted)
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 2)
                Text(path.isEmpty ? "Choose" : "Change").font(.system(size: 12, weight: .medium)).foregroundColor(accent)
            }.contentShape(Rectangle())
        }.buttonStyle(.plain).help(path.isEmpty ? "Choose \(title)" : path)
            .accessibilityLabel("Choose \(title)")
    }
}
struct PercentileField: View {
    @Binding var value: Double
    var resetToken = 0
    @State private var text = ""
    @State private var invalid = false
    @FocusState private var editing: Bool
    private func commit() {
        do { value = try parsePercentile(text); invalid = false }
        catch { invalid = true }
    }
    var body: some View {
        TextField("0.95", text: $text)
            .font(.system(size: 12, weight: .medium, design: .monospaced))
            .multilineTextAlignment(.trailing).textFieldStyle(.roundedBorder).frame(width: 86)
            .focused($editing).foregroundColor(invalid ? .red : ink)
            .accessibilityLabel("Return percentile u value")
            .help(invalid ? "Enter a number from 0.1 to 0.999." : "Type u, then press Return. Range: 0.1 to 0.999.")
            .onAppear { text = String(format: "%.6g", value) }
            .onSubmit { commit() }
            .whenChanged(editing) { focused in if !focused { commit() } }
            .whenChanged(value) { next in
                if (try? parsePercentile(text)) != next { text = String(format: "%.6g", next) }
                invalid = false
            }
            .whenChanged(resetToken) { _ in text = String(format: "%.6g", value); invalid = false }
            .onExitCommand { text = String(format: "%.6g", value); invalid = false; editing = false }
    }
}
struct PlayWindow: View {
    @ObservedObject var controller: MatchController
    @State private var options = false
    private var practice: Bool { controller.settings.mode == "play" }
    private var watching: Bool { controller.settings.mode == "watch" }

    private var preferences: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Picker("Mode", selection: $controller.settings.mode) {
                    Text("Practice").tag("play")
                    Text("CPU match").tag("cpu")
                    Text("Watch bots").tag("watch")
                }.pickerStyle(.segmented).labelsHidden().disabled(controller.running || controller.tournament != nil)
                    .whenChanged(controller.settings.mode) { mode in
                        if mode == "play" { controller.settings.uncapped = false }
                        if mode == "cpu" && controller.settings.player1_character == "SHEIK" { controller.settings.player1_character = "CPTFALCON" }
                    }
                SelectRow(label: "Model", value: $controller.settings.model,
                    choices: controller.catalog.models.map { Choice(id: $0.id, title: $0.title, detail: $0.detail) })
                    .disabled(controller.running)
                if controller.settings.model == "o59" {
                    SelectRow(label: "Delay / replan interval (frames)", value: $controller.settings.o59_timing,
                              choices: ["2/1", "2/2", "3/3", "4/2", "6/3", "8/4"].map { Choice(id: $0, title: $0) })
                        .disabled(controller.running)
                }
                if watching {
                    SelectRow(label: "Player 1 identity", value: $controller.settings.player1_identity, choices: controller.selectedPolicy.identities)
                }
                SelectRow(label: watching ? "Player 2 identity" : "Bot identity", value: $controller.settings.player2_identity, choices: controller.selectedPolicy.identities)
                Group {
                    if controller.settings.model == "u3584" {
                        Picker("Replan interval (frames)", selection: $controller.settings.u3584_replan) {
                            ForEach(1...4, id: \.self) { interval in
                                Text(String(interval)).tag(interval)
                            }
                        }
                        .pickerStyle(.segmented)
                        .disabled(controller.running)
                        Text(controller.settings.u3584_replan.isMultiple(of: 2)
                             ? "18-frame delay"
                             : "18-frame delay. Experimental shortened plan.")
                            .foregroundStyle(.secondary)
                    } else {
                        HStack {
                            Text("Return percentile")
                            Spacer()
                            PercentileField(value: $controller.settings.percentile)
                        }
                        Slider(value: $controller.settings.percentile, in: 0.1...0.999, step: 0.001)
                    }
                    if controller.settings.model == "o65" {
                        Text("Lambda  " + String(format: "%.3g", controller.settings.lambda_value))
                        Slider(value: Binding(get: { log10(controller.settings.lambda_value) },
                                              set: { controller.settings.lambda_value = pow(10, $0) }), in: -2...2, step: 0.01)
                    }
                    if watching {
                        Stepper("Player 1 stocks to lose: \(controller.settings.player1_sd_stocks)", value: $controller.settings.player1_sd_stocks, in: 0...4)
                    }
                    Stepper("Bot stocks to lose: \(controller.settings.player2_sd_stocks)", value: $controller.settings.player2_sd_stocks, in: 0...4)
                    Toggle("Uncapped speed (muted)", isOn: $controller.settings.uncapped).disabled(controller.running)
                }
                Divider()
                Button { controller.openLogs() } label: { Label("Logs & replays", systemImage: "folder") }
            }.padding(20)
        }.frame(width: 330, height: 490).preferredColorScheme(.light).tint(accent)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Text("H").font(.system(size: 25, weight: .black, design: .rounded)).foregroundColor(.white)
                    .frame(width: 42, height: 42).background(accent.gradient).clipShape(RoundedRectangle(cornerRadius: 12))
                Text("HAL").font(.system(size: 25, weight: .bold)).tracking(-0.8)
                Spacer()
                if controller.settings.uncapped { Text("Uncapped").foregroundColor(accent) }
                Button { options.toggle() } label: {
                    Image(systemName: "slider.horizontal.3").font(.system(size: 16, weight: .medium))
                        .frame(width: 36, height: 36).background(panel).clipShape(Circle())
                }.buttonStyle(.plain).accessibilityLabel("Settings").help("Settings")
                    .popover(isPresented: $options, arrowEdge: .bottom) { preferences }
            }
            if let series = controller.tournament {
                SetPanel(controller: controller, series: series)
            } else {
                setup
            }
        }.padding(24).padding(.top, 8)
            .frame(width: 520).background(wash).foregroundColor(ink)
            .preferredColorScheme(.light).tint(accent)
            .whenChanged(controller.settings) { _ in controller.settingsChanged() }
    }

    private var setupTitle: String {
        if practice { return controller.bestOf == 0 ? "Practice" : "Tournament" }
        return controller.running && !controller.waiting ? "Next game" : watching ? "Watch bots" : "CPU match"
    }

    private var startTitle: String {
        if controller.waiting { return practice ? "Character select" : "Play again" }
        if practice { return controller.bestOf == 0 ? "Start practice" : "Start set" }
        return "Start match"
    }

    @ViewBuilder private var setup: some View {
        Card(title: setupTitle) {
            if practice {
                Picker("Format", selection: $controller.bestOf) {
                    Text("Free play").tag(0)
                    Text("Best of 3").tag(3)
                    Text("Best of 5").tag(5)
                }.pickerStyle(.segmented).labelsHidden().disabled(controller.running)
            }
            HStack(spacing: 12) {
                SelectRow(label: watching ? "Player 2" : "Bot character", value: $controller.settings.character, choices: controller.catalog.characters)
                if !practice {
                    SelectRow(label: "Stage", value: $controller.settings.stage, choices: controller.catalog.stages)
                }
            }
            if practice {
                HStack {
                    Label("Port 1", systemImage: "gamecontroller").foregroundColor(muted)
                    Spacer()
                    if controller.bestOf == 0 {
                        Toggle("Return to character select", isOn: $controller.autoRematch).toggleStyle(.switch).controlSize(.small)
                    } else {
                        Label("Loser picks the next stage", systemImage: "flag.fill").foregroundColor(accent)
                    }
                }.font(.system(size: 12))
            } else {
                SelectRow(label: watching ? "Player 1" : "Level 9 CPU", value: $controller.settings.player1_character, choices: controller.catalog.characters.filter { watching || $0.id != "SHEIK" })
            }
        }
        Card(title: "Game files") {
            FileRow(title: "Slippi Dolphin", path: controller.settings.slippi, icon: "macwindow") { controller.chooseFile(slippi: true) }
            Divider()
            FileRow(title: "Melee disc image", path: controller.settings.iso, icon: "opticaldisc") { controller.chooseFile(slippi: false) }
        }.disabled(controller.running)
        HStack(spacing: 12) {
            if controller.running && !controller.waiting {
                Button("End session") { controller.stop() }.buttonStyle(ActionStyle()).disabled(controller.stopping)
            } else {
                if controller.waiting {
                    Button("End session") { controller.stop() }.buttonStyle(ActionStyle()).disabled(controller.stopping)
                }
                Button { controller.start() } label: {
                    Label(startTitle, systemImage: "play.fill")
                        .frame(maxWidth: .infinity)
                }.buttonStyle(ActionStyle(prominent: true)).disabled(!controller.ready || controller.stopping).keyboardShortcut(.return, modifiers: .command)
            }
            if controller.running && !controller.waiting {
                Text(controller.status).font(.system(size: 12)).foregroundColor(muted).lineLimit(2)
            }
        }
        if controller.failed || controller.waiting || (!controller.running && controller.status.contains("fps")) {
            Text(controller.status).font(.system(size: 12)).foregroundColor(controller.failed ? .red : muted).textSelection(.enabled)
        }
    }
}

private let berry = Color(red: 0.77, green: 0.26, blue: 0.42)

private struct SetBadge: View {
    let finished: Bool
    var body: some View {
        ZStack {
            ForEach(0..<6) { i in
                Capsule().fill(i.isMultiple(of: 2) ? berry.opacity(0.6) : accent.opacity(0.6))
                    .frame(width: 4, height: 8).rotationEffect(.degrees(Double(i * 37)))
                    .offset(x: CGFloat([-60, -43, -54, 50, 60, 44][i]), y: CGFloat([-4, -21, 17, -18, 3, 21][i]))
            }
            Image(systemName: finished ? "trophy.fill" : "star.fill")
                .font(.system(size: 54, weight: .bold)).foregroundStyle(Color(red: 1, green: 0.73, blue: 0.22).gradient)
                .shadow(color: .orange.opacity(0.25), radius: 0, y: 3)
            HStack(spacing: 4) {
                Capsule().frame(width: 3, height: 6)
                Circle().trim(from: 0.05, to: 0.45).stroke(style: StrokeStyle(lineWidth: 2, lineCap: .round))
                    .frame(width: 7, height: 7)
                Capsule().frame(width: 3, height: 6)
            }.foregroundColor(Color(red: 0.31, green: 0.19, blue: 0.12)).offset(y: finished ? -10 : 3)
        }.frame(height: 64).accessibilityHidden(true)
    }
}

private struct SetPanel: View {
    @ObservedObject var controller: MatchController
    let series: Tournament
    private var bot: String {
        controller.catalog.characters.first { $0.id == series.character }?.title ?? series.character
    }
    private func stage(_ id: String) -> String {
        controller.catalog.stages.first { $0.id == id }?.title ?? id
    }
    private var hint: String {
        if series.finished { return series.wins > series.losses ? "You win!" : "HAL wins!" }
        if let pick = series.counterpick { return "HAL picks " + stage(pick) }
        return series.games.isEmpty ? "Choose the opening stage" : "Your stage pick"
    }
    private func score(_ label: String, _ value: Int, _ color: Color) -> some View {
        VStack(spacing: 4) {
            Text(label).font(.system(size: 13, weight: .semibold, design: .rounded))
            Text(String(value)).font(.system(size: 42, weight: .heavy, design: .rounded))
            HStack(spacing: 5) {
                ForEach(0...series.bestOf / 2, id: \.self) { index in
                    Circle().fill(color.opacity(index < value ? 1 : 0.15)).frame(width: 8, height: 8)
                }
            }
        }.foregroundColor(color).frame(maxWidth: .infinity)
    }
    private func stocks(_ count: Int, _ color: Color) -> some View {
        HStack(spacing: 3) {
            if count == 0 {
                Image(systemName: "heart").foregroundColor(muted.opacity(0.5))
            } else if count > 4 {
                Image(systemName: "heart.fill")
                Text(String(count))
            } else {
                ForEach(0..<count, id: \.self) { _ in Image(systemName: "heart.fill") }
            }
        }.font(.system(size: 12, weight: .bold, design: .rounded)).foregroundColor(color)
            .frame(width: 70).accessibilityElement(children: .ignore).accessibilityLabel("\(count) stocks")
    }
    var body: some View {
        VStack(spacing: 16) {
            Text(series.finished ? "BEST OF \(series.bestOf)   /   RESULTS" : "BEST OF \(series.bestOf)   /   GAME \(series.games.count + 1)")
                .font(.system(size: 11, weight: .bold, design: .rounded)).tracking(1.4).foregroundColor(muted)
            HStack(spacing: 0) {
                score("You", series.wins, accent)
                SetBadge(finished: series.finished).frame(width: 130)
                score("HAL · " + bot, series.losses, berry)
            }
            Text(hint).font(.system(size: 19, weight: .bold, design: .rounded))
            if !series.finished && !controller.setNote.isEmpty {
                Text(controller.setNote).font(.system(size: 12)).foregroundColor(muted)
            }
            ForEach(series.games.indices, id: \.self) { i in
                let game = series.games[i]
                let color = game.winner == 1 ? accent : berry
                HStack(spacing: 4) {
                    stocks(game.human, accent)
                    HStack(spacing: 6) {
                        Text(String(i + 1)).foregroundColor(.white).frame(width: 19, height: 19)
                            .background(color).clipShape(Circle())
                        Text(stage(game.stage))
                    }.frame(maxWidth: .infinity)
                    stocks(game.bot, berry)
                }.font(.system(size: 12, weight: .bold, design: .rounded)).padding(.vertical, 10)
                    .background(color.opacity(0.075)).clipShape(RoundedRectangle(cornerRadius: 12))
                    .accessibilityElement(children: .combine)
                    .accessibilityValue(game.winner == 1 ? "You won" : "HAL won")
            }
        }.padding(22).frame(maxWidth: .infinity).background(panel).clipShape(RoundedRectangle(cornerRadius: 22))
        HStack {
            Button(series.finished ? "Done" : "End set") { controller.endSet() }.buttonStyle(ActionStyle())
            if series.finished {
                Button { controller.anotherSet() } label: {
                    Label("Another Bo\(series.bestOf)", systemImage: "arrow.clockwise").frame(maxWidth: .infinity)
                }.buttonStyle(ActionStyle(prominent: true)).disabled(!controller.ready)
            } else if !controller.running || controller.waiting {
                Button("Resume set") { controller.start() }.buttonStyle(ActionStyle(prominent: true)).disabled(!controller.ready)
            } else {
                Spacer()
                Text(controller.stopping ? "Closing Dolphin..." : "Press Start and pick the stage in Dolphin").font(.system(size: 12)).foregroundColor(muted)
            }
        }.disabled(controller.stopping)
        if controller.failed {
            Text(controller.status).font(.system(size: 12)).foregroundColor(.red)
        }
    }
}
