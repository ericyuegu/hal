import SwiftUI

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
struct ModeCard: View {
    let title: String
    let detail: String
    let icon: String
    let selected: Bool
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: icon).font(.system(size: 22, weight: .medium)).foregroundColor(selected ? accent : muted)
                    .frame(width: 30)
                VStack(alignment: .leading, spacing: 5) {
                    Text(title).font(.system(size: 14, weight: .semibold)).foregroundColor(ink)
                    Text(detail).font(.system(size: 11)).foregroundColor(muted)
                }
                Spacer(minLength: 0)
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 16)).foregroundColor(selected ? accent : muted.opacity(0.4))
            }.padding(14).frame(maxWidth: .infinity, minHeight: 48)
                .background(selected ? accent.opacity(0.07) : wash)
                .clipShape(RoundedRectangle(cornerRadius: 14))
                .overlay(RoundedRectangle(cornerRadius: 14).stroke(selected ? accent.opacity(0.7) : line, lineWidth: 1))
                .contentShape(RoundedRectangle(cornerRadius: 14))
        }.buttonStyle(.plain)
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
                    Text(path.isEmpty ? "Choose a file..." : URL(fileURLWithPath: path).lastPathComponent)
                        .font(.system(size: 11)).foregroundColor(path.isEmpty ? accent : muted)
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 2)
                Image(systemName: "folder").font(.system(size: 12)).foregroundColor(muted)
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
            .onChange(of: editing) { focused in if !focused { commit() } }
            .onChange(of: value) { next in
                if (try? parsePercentile(text)) != next { text = String(format: "%.6g", next) }
                invalid = false
            }
            .onChange(of: resetToken) { _ in text = String(format: "%.6g", value); invalid = false }
            .onExitCommand { text = String(format: "%.6g", value); invalid = false; editing = false }
    }
}
struct PlayWindow: View {
    @ObservedObject var controller: MatchController
    @State private var advanced = false
    @State private var resetToken = 0
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 14) {
                ZStack {
                    RoundedRectangle(cornerRadius: 13).fill(accent)
                    Text("H").font(.system(size: 29, weight: .black, design: .rounded)).foregroundColor(.white)
                }.frame(width: 50, height: 50)
                VStack(alignment: .leading, spacing: 4) {
                    Text("HAL Play").font(.system(size: 29, weight: .semibold)).tracking(-0.9)
                    Text("Melee   /   Local matches").font(.system(size: 12)).foregroundColor(muted)
                }
                Spacer()
                HStack(spacing: 6) {
                    Circle().fill(Color(red: 0.4, green: 0.78, blue: 0.6)).frame(width: 5, height: 5)
                    Text(controller.settings.uncapped ? "UNCAPPED" : "REAL TIME").font(.system(size: 9, weight: .semibold)).tracking(1.3).foregroundColor(muted)
                }.padding(.horizontal, 12).padding(.vertical, 8).background(wash).clipShape(Capsule())
            }.padding(.top, 5)
            HStack(spacing: 12) {
                ModeCard(title: "Play HAL", detail: "Adapter on port 1", icon: "gamecontroller", selected: controller.settings.mode == "play") { controller.settings.mode = "play"; controller.settings.uncapped = false }
                ModeCard(title: "CPU match", detail: "Bot vs. level 9", icon: "cpu", selected: controller.settings.mode == "cpu") { controller.settings.mode = "cpu" }
                ModeCard(title: "Watch bots", detail: "HAL vs. HAL", icon: "play.rectangle", selected: controller.settings.mode == "watch") { controller.settings.mode = "watch" }
            }.disabled(controller.running)
            ScrollView {
            HStack(alignment: .top, spacing: 16) {
                VStack(spacing: 16) {
                Card(title: "Match") {
                    SelectRow(label: "Model", value: $controller.settings.model,
                              choices: controller.catalog.models.map { Choice(id: $0.id, title: $0.title, detail: $0.detail) }).disabled(controller.running)
                    if controller.settings.model == "o59" {
                        SelectRow(label: "Delay / replan interval (frames)", value: $controller.settings.o59_timing,
                                  choices: ["2/1", "2/2", "3/3", "4/2", "6/3", "8/4"].map { Choice(id: $0, title: $0) }).disabled(controller.running)
                    }
                    Toggle(isOn: $controller.settings.uncapped) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Uncapped speed").font(.system(size: 13, weight: .semibold))
                            Text(controller.settings.uncapped ? "Native resolution, audio muted" : "Normal game speed")
                                .font(.system(size: 11)).foregroundColor(muted)
                        }
                    }.toggleStyle(.switch).disabled(controller.running)
                    if controller.settings.mode != "play" {
                        SelectRow(label: controller.settings.mode == "cpu" ? "CPU character" : "Player 1", value: $controller.settings.player1_character, choices: controller.catalog.characters)
                    }
                    SelectRow(label: controller.settings.mode == "watch" ? "Player 2" : "Bot character", value: $controller.settings.character, choices: controller.catalog.characters)
                    SelectRow(label: "Stage", value: $controller.settings.stage, choices: controller.catalog.stages)
                    Button { advanced.toggle() } label: { Label("Match options", systemImage: "gearshape").font(.system(size: 11)).foregroundColor(muted) }
                        .buttonStyle(.plain).frame(maxWidth: .infinity, alignment: .leading)
                        .popover(isPresented: $advanced, arrowEdge: .trailing) {
                            VStack(alignment: .leading, spacing: 16) {
                                Text("Starting stock handicap").font(.system(size: 13, weight: .semibold))
                                Text("Give away stocks before the bots begin playing.").font(.system(size: 11)).foregroundColor(muted)
                                if controller.settings.mode == "watch" {
                                    Stepper("Player 1: SD first \(controller.settings.player1_sd_stocks)", value: $controller.settings.player1_sd_stocks, in: 0...4)
                                }
                                Stepper("\(controller.settings.mode == "watch" ? "Player 2" : "Bot"): SD first \(controller.settings.player2_sd_stocks)", value: $controller.settings.player2_sd_stocks, in: 0...4)
                            }.font(.system(size: 12)).padding(20).frame(width: 310).preferredColorScheme(.light)
                        }
                }.disabled(controller.running && !controller.waiting)
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: controller.settings.mode == "play" ? "cable.connector" : "person.2")
                        .font(.system(size: 14)).foregroundColor(accent.opacity(0.85)).frame(width: 20)
                    Text(controller.settings.mode == "play" ? "Choose your character in Dolphin. Your adapter controls port 1." : controller.settings.mode == "cpu" ? "HAL plays a level 9 CPU on port 1." : "Each bot samples its own actions from the selected model.")
                        .font(.system(size: 12)).foregroundColor(muted).lineSpacing(4).fixedSize(horizontal: false, vertical: true)
                }.padding(.horizontal, 10).padding(.top, 3)
                }
                VStack(spacing: 16) {
                    Card(title: "Game files") {
                        FileRow(title: "Slippi Dolphin", path: controller.settings.slippi, icon: "app") { controller.chooseFile(slippi: true) }
                        Rectangle().fill(line).frame(height: 1)
                        FileRow(title: "Melee disc image", path: controller.settings.iso, icon: "opticaldisc") { controller.chooseFile(slippi: false) }
                    }.disabled(controller.running)
                    Card(title: "Bot settings") {
                        VStack(spacing: 8) {
                            HStack {
                                Text("u").font(.system(size: 12, weight: .semibold))
                                Text("Return percentile").font(.system(size: 11)).foregroundColor(muted)
                                Spacer()
                                PercentileField(value: $controller.settings.percentile, resetToken: resetToken)
                            }
                            Slider(value: $controller.settings.percentile, in: 0.1...0.999, step: 0.001).tint(accent)
                                .accessibilityLabel("Return percentile u")
                                .help("Adjust during play. Newly planned actions use the updated value.")
                        }
                        if controller.settings.model == "o65" {
                        VStack(spacing: 8) {
                            HStack {
                                Text("λ").font(.system(size: 12, weight: .semibold))
                                Text("Lambda").font(.system(size: 11)).foregroundColor(muted)
                                Spacer()
                                Text(controller.settings.model != "o65" ? "Not used" : String(format: "%.3g", controller.settings.lambda_value))
                                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                            }
                            Slider(value: Binding(get: { log10(controller.settings.lambda_value) },
                                                  set: { controller.settings.lambda_value = pow(10, $0) }), in: -2...2, step: 0.01)
                                .tint(accent).accessibilityLabel("Lambda, logarithmic scale")
                                .help("0.01 to 100, on a logarithmic scale. Available with O65.")
                        }
                        }
                        HStack {
                            Text("Adjust while the match runs.")
                                .font(.system(size: 10)).foregroundColor(muted)
                            Spacer()
                            Button("Reset") { controller.settings.percentile = 0.95; controller.settings.lambda_value = 1.0; resetToken += 1 }
                                .buttonStyle(.plain).font(.system(size: 10, weight: .medium)).foregroundColor(muted)
                        }
                    }
                    Card(title: "Player identity") {
                        if controller.settings.mode == "watch" {
                            SelectRow(label: "Player 1", value: $controller.settings.player1_identity, choices: controller.selectedPolicy.identities)
                        }
                        SelectRow(label: controller.settings.mode == "watch" ? "Player 2" : "Bot", value: $controller.settings.player2_identity, choices: controller.selectedPolicy.identities)
                        Text("Choose a rank or connect code before starting the next game.")
                            .font(.system(size: 11)).foregroundColor(muted)
                    }.disabled(controller.running && !controller.waiting)
                }
            }
            }
            Rectangle().fill(line).frame(height: 1)
            HStack(spacing: 8) {
                if controller.running { ProgressView().controlSize(.mini).scaleEffect(0.8).frame(width: 12) }
                else { Circle().fill(controller.failed ? .red : muted).frame(width: 6, height: 6) }
                Text(!controller.ready && !controller.running ? controller.readinessMessage : controller.status)
                    .font(.system(size: 12)).foregroundColor(controller.failed ? .red : muted).lineLimit(2)
                Spacer()
            }.frame(minHeight: 18)
            HStack(spacing: 10) {
                Button { controller.openLogs() } label: { Label("Logs & replays", systemImage: "folder") }
                    .buttonStyle(.plain).font(.system(size: 11)).foregroundColor(muted)
                Spacer()
                Button { controller.stop() } label: { Text("Stop") }.buttonStyle(ActionStyle()).disabled(!controller.running || controller.stopping)
                Button { controller.stop(rematch: true) } label: { Image(systemName: "arrow.clockwise") }.buttonStyle(ActionStyle()).disabled(!controller.ready || controller.stopping).help("Rematch").accessibilityLabel("Rematch")
                Button { controller.start() } label: {
                    Label(controller.waiting ? "Start next game" : controller.settings.mode == "watch" ? "Start watching" : "Start match", systemImage: "play.fill").frame(minWidth: 115)
                }.buttonStyle(ActionStyle(prominent: true)).disabled(!controller.ready || (controller.running && !controller.waiting)).keyboardShortcut(.return, modifiers: .command)
            }
        }.padding(24)
            .frame(minWidth: 720, idealWidth: 800, maxWidth: .infinity, minHeight: 600, idealHeight: 850, maxHeight: .infinity)
            .background(wash).foregroundColor(ink)
            .preferredColorScheme(.light).tint(accent)
            .onChange(of: controller.settings) { _ in controller.settingsChanged() }
    }
}
