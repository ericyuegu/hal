import Foundation

struct SetGame: Codable {
    let stage: String
    let winner: Int
    let human: Int
    let bot: Int

    var valid: Bool {
        !stage.isEmpty && (1...2).contains(winner) && (0...99).contains(human) && (0...99).contains(bot)
    }
}

struct GameReport: Decodable {
    enum Status: String, Decodable { case completed, quit, unverified }
    let version: Int
    let game: Int
    let status: Status
    let result: SetGame?
}

struct Tournament: Codable {
    let version: Int
    let bestOf: Int
    let character: String
    private(set) var games: [SetGame] = []
    private(set) var counterpick: String?
    var wins: Int { games.filter { $0.winner == 1 }.count }
    var losses: Int { games.count - wins }
    var finished: Bool { max(wins, losses) > bestOf / 2 }

    init(bestOf: Int, character: String) {
        version = 1
        self.bestOf = bestOf
        self.character = character
    }

    func validate(_ catalog: Catalog) throws {
        guard version == 1, [3, 5].contains(bestOf), games.count <= bestOf,
              catalog.characters.contains(where: { $0.id == character }),
              games.allSatisfy({ $0.valid }),
              games.dropLast().filter({ $0.winner == 1 }).count <= bestOf / 2,
              games.dropLast().filter({ $0.winner == 2 }).count <= bestOf / 2,
              (counterpick != nil) == (!finished && games.last?.winner == 1),
              counterpick == nil || catalog.stages.contains(where: { $0.id == counterpick })
        else { throw SettingsError.invalid }
    }

    mutating func record(_ report: GameReport, game: Int, catalog: Catalog) throws {
        guard !finished, report.version == 1, report.game == game,
              (report.status == .completed) == (report.result != nil) else { throw SettingsError.invalid }
        guard let result = report.result else { return }
        games.append(result)
        counterpick = !finished && result.winner == 1
            ? catalog.stages.filter { $0.id != result.stage }.randomElement()?.id : nil
        try validate(catalog)
    }
}
