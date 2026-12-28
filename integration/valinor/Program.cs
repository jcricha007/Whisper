using System.Security.Cryptography;
using System.Text.Json;
using Valinor.Projects;
using Valinor.Protocol;

internal static class Bridge
{
    const string App = "whisper.cfd";
    const string Release = "0.17.0";
    const string Format = "whisper-cfd-session/1";
    const long Limit = 512L * 1024 * 1024;

    // The launcher supplies explicit local paths. A project never selects a path.
    sealed record Job(string Operation, string? Project, string? Output, string? Session,
        string? Expected, string? SessionHash, Guid? Document, Guid? Revision);
    static bool IsSession(Document d) => d.Owner == App && d.Format == Format;
    static string Hash(Stream file) => Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant();
    static void Print(object obj) => Console.WriteLine(JsonSerializer.Serialize(obj));

    static void Transfer(Job j, string work)
    {
        bool create = j.Operation == "create";
        bool listing = j.Operation == "list";
        var store = new ChunkStore(work);
        ProjectState state;
        string? fingerprint = null;
        if (create)
            state = ProjectState.New(Guid.NewGuid(), "WHISPER study");
        else
        {
            using var guard = File.OpenRead(j.Project!);
            fingerprint = Hash(guard);
            if (!listing && j.Expected != fingerprint)
                throw new InvalidDataException("Project changed. Inspect it again before copying.");
            state = Portable.Open(j.Project!, listing ? null : store).Project;
        }
        var documents = j.Revision == null ? state.Documents :
            state.History.Single(r => r.Id == j.Revision).Documents;
        if (listing)
        {
            Print(new {
                snapshot = fingerprint, project = state.Id, generation = state.Generation,
                documents = documents.Select(d => new {
                    id = d.Id, name = d.Name, owner = d.Owner, format = d.Format, sequence = d.Sequence,
                    session = IsSession(d), bytes = d.Data.Bytes, sha256 = d.Data.Digest.ToLowerInvariant()
                }),
                history = state.History.Select(r => new { id = r.Id, name = r.Name })
            });
            return;
        }
        if (j.Operation == "extract")
        {
            var candidates = documents.Where(d => IsSession(d) && (j.Document == null || d.Id == j.Document)).ToArray();
            if (candidates.Length != 1 || candidates[0].Data.Bytes > Limit)
                throw new InvalidDataException("Select one supported WHISPER session by ID within the transfer limit.");
            using var target = new FileStream(j.Output!, FileMode.CreateNew, FileAccess.Write);
            store.CopyTo(candidates[0].Data, target);
            Print(new { sha256 = candidates[0].Data.Digest.ToLowerInvariant() });
            return;
        }
        if (j.Operation is not ("create" or "add" or "revise") || j.Revision != null)
            throw new InvalidDataException("Unsupported project operation.");
        using var file = File.OpenRead(j.Session!);
        if (file.Length > Limit || Hash(file) != j.SessionHash)
            throw new InvalidDataException("Session changed during transfer.");
        file.Position = 0;
        var data = store.Put(file);
        Document updated;
        Document[] next;
        if (j.Operation == "revise")
        {
            var old = documents.SingleOrDefault(d => d.Id == j.Document && IsSession(d))
                ?? throw new InvalidDataException("Choose a current WHISPER document to revise.");
            updated = old with { Data = data, Producer = Release, Sequence = checked(old.Sequence + 1) };
            next = documents.Select(d => d.Id == old.Id ? updated : d).ToArray();
        }
        else
        {
            updated = new Document(Guid.NewGuid(), Path.GetFileName(j.Session!), App, Format, Release, 0, data);
            next = [.. documents, updated];
        }
        if (!create)
        {
            var previous = new Revision(Guid.NewGuid(), state.Parent, "Before WHISPER " + j.Operation,
                DateTimeOffset.UtcNow, documents);
            state = state with { History = [.. state.History, previous], Parent = previous.Id };
        }
        var copy = state with { Documents = next, Generation = checked(state.Generation + 1) };
        Portable.WriteNew(j.Output!, Snapshot.Pin(copy), store);
        using var result = File.OpenRead(j.Output!);
        Print(new { snapshot = Hash(result), project = copy.Id, document = updated.Id,
            sequence = updated.Sequence, generation = copy.Generation });
    }

    // v1 exchanges only the read-only summary produced by WHISPER. No file access here.
    static async Task Review()
    {
        var input = Console.OpenStandardInput();
        var output = Console.OpenStandardOutput();
        int request = 0;
        Guid id = Guid.Empty;
        string? text = null;
        while (await Wire.ReadAsync(input, default) is { } message)
        {
            if (!message.Matches(App, Release) || message.Sequence != 0 || message.Request != ++request)
                throw new InvalidDataException("Incompatible review request.");
            if (request == 1 && message.Kind == "Hello" && message.Document == Guid.Empty && message.Value == null)
            {
                await Wire.WriteAsync(output, message with { Kind = "Ready" }, default);
                continue;
            }
            if (message.Value is not { } draft || message.Document == Guid.Empty)
                throw new InvalidDataException("Missing review document.");
            draft.Validate();
            if (request == 2 && message.Kind == "OpenDocument")
            {
                id = message.Document;
                text = draft.Text;
            }
            else if (request < 3 || message.Document != id || message.Kind != "Checkpoint" || draft.Text != text)
                throw new InvalidDataException("Review is read-only. Edit a copy in WHISPER.");
            await Wire.WriteAsync(output, message with { Kind = "State" }, default);
        }
    }

    static async Task<int> Main(string[] args)
    {
        try
        {
            if (args is ["--review"]) await Review();
            else if (args.Length == 0)
            {
                var job = JsonSerializer.Deserialize<Job>(Console.ReadLine() ?? "") ?? throw new InvalidDataException();
                var scratch = Directory.CreateTempSubdirectory("whisper-project-");
                try { Transfer(job, scratch.FullName); }
                finally { scratch.Delete(recursive: true); }
            }
            else throw new InvalidDataException("Unsupported invocation.");
            return 0;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine(e.Message);
            return 1;
        }
    }
}
