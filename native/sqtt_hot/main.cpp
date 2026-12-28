// Ties every instruction packet of a gfx11 thread trace stream to an instruction of its shader.
//
//   sqtt-hot TABLE FILE OFFSET SIZE [--markers] [--waves FILE] [--paths] [--draws]
//
// TABLE is written by hot.py; OFFSET and SIZE say where in FILE the stream of one shader engine is. The result goes
// to standard output as lines of tab-separated fields; the first field says what a line is (see print_results).
// --paths adds per-program wave groups by the first-visit outcomes of conditional branches (lines G and J) and the
// target-scissor register writes (line T).
// --draws adds the writes to the draw size registers VGT_NUM_INDICES and VGT_NUM_INSTANCES (line N).
//
// The packet layout follows AMD's rocprof-trace-decoder (MIT, ROCm/rocm-systems). The way from a packet to an
// instruction is our own: the program registers in the stream give the entry points, and a wave belongs to the
// shader whose code can produce exactly the packets the wave left behind, from its entry point to its s_endpgm.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{

// ---- the stream -------------------------------------------------------------------------------------------------

enum class Packet
{
    Unknown,
    Instruction,
    Vector,
    Immediate,
    ImmediateMask,
    WaveStart,
    WaveEnd,
    Register,
    Header,
    Timestamp,
    ShortTime,
    Padding,
    Other,
};

struct Layout
{
    Packet packet;
    unsigned pattern;      // value of the lowest bits
    unsigned pattern_bits; // how many of them
    unsigned length;       // of the packet, in bits
    unsigned time_begin;   // the field with the time since the packet before
    unsigned time_end;
};

constexpr Layout kLayouts[] = {
    {Packet::Instruction, 0x02, 3, 20, 4, 7},
    {Packet::Vector, 0x03, 3, 12, 3, 6},
    {Packet::Immediate, 0x0d, 4, 12, 4, 7},
    {Packet::ImmediateMask, 0x04, 5, 24, 5, 8},
    {Packet::WaveStart, 0x0c, 5, 32, 5, 7},
    {Packet::WaveEnd, 0x15, 5, 20, 5, 8},
    {Packet::Register, 0x09, 4, 64, 4, 7},
    {Packet::Header, 0x11, 7, 64, 0, 0},
    {Packet::Timestamp, 0x01, 7, 48, 12, 48},
    {Packet::ShortTime, 0x08, 4, 8, 4, 8},
    {Packet::Padding, 0x00, 4, 4, 0, 0},
    {Packet::Other, 0x0e, 4, 8, 4, 6},   // vector unit at work
    {Packet::Other, 0x0f, 4, 8, 4, 6},   // memory unit at work
    {Packet::Other, 0x14, 5, 24, 5, 8},  // waves ready
    {Packet::Other, 0x21, 7, 64, 8, 11}, // new program counter
    {Packet::Other, 0x1c, 5, 48, 5, 7},  // wave start, ray tracing form
    {Packet::Other, 0x05, 5, 20, 5, 8},  // wave allocated
    {Packet::Other, 0x06, 5, 52, 5, 8},  // shader data
    {Packet::Other, 0x16, 5, 28, 5, 8},  // shader data, short
    {Packet::Other, 0x31, 7, 48, 7, 9},  // utilisation
    {Packet::Other, 0x51, 7, 24, 7, 16}, // miscellaneous
    {Packet::Other, 0x61, 8, 24, 8, 11}, // event
    {Packet::Other, 0xe1, 8, 32, 8, 11}, // event of the front end
    {Packet::Other, 0x71, 7, 64, 7, 10}, // register at the start
};

constexpr unsigned kNibble = 4;
constexpr unsigned kWordBits = 64;
constexpr int64_t kShortTimeBase = 4;   // a short time packet counts from here
constexpr unsigned kTimestampIsClock = 9; // set: the packet pairs clocks and does not move the time

uint64_t bits(uint64_t value, unsigned begin, unsigned end)
{
    return (value >> begin) & ((uint64_t{1} << (end - begin)) - 1);
}

class Reader
{
public:
    explicit Reader(std::vector<uint8_t> data) : data_(std::move(data))
    {
        end_ = data_.size() * 8;
        data_.resize(data_.size() + 2 * sizeof(uint64_t), 0); // a word read at the end stays inside
        for (unsigned low = 0; low < table_.size(); ++low)
        {
            table_[low] = {Packet::Unknown, 0, 0, kNibble, 0, 0};
            for (const Layout &layout : kLayouts)
                if (bits(low, 0, layout.pattern_bits) == layout.pattern)
                    table_[low] = layout;
        }
    }

    // The next packet that is no padding and no bare time. False at the end of the stream.
    bool next()
    {
        while (position_ + kNibble <= end_)
        {
            uint64_t word = 0;
            std::memcpy(&word, &data_[position_ / 8], sizeof word);
            if (position_ % 8)
                word = word >> kNibble | uint64_t{data_[position_ / 8 + 8]} << (kWordBits - kNibble);
            const Layout &layout = table_[word & 0xff];
            if (position_ + layout.length > end_)
                return false;
            position_ += layout.length;
            raw = layout.length < kWordBits ? bits(word, 0, layout.length) : word;
            packet = layout.packet;
            if (packet == Packet::Timestamp && bits(raw, kTimestampIsClock, kTimestampIsClock + 1))
                return true; // a clock point: passed on without moving time
            if (layout.time_end)
                time += static_cast<int64_t>(bits(raw, layout.time_begin, layout.time_end));
            if (packet == Packet::ShortTime)
                time += kShortTimeBase;
            if (packet != Packet::ShortTime && packet != Packet::Padding && packet != Packet::Timestamp)
                return true;
        }
        return false;
    }

    Packet packet = Packet::Unknown;
    uint64_t raw = 0;
    int64_t time = 0;

private:
    std::vector<uint8_t> data_;
    std::array<Layout, 256> table_{};
    size_t position_ = 0; // in bits
    size_t end_ = 0;
};

// ---- the shaders ------------------------------------------------------------------------------------------------

// The letters hot.py gives an instruction.
enum Kind : char
{
    kSilent = '-',   // leaves no packet
    kEnd = 'X',      // s_endpgm
    kConstant = 'c', // scalar load
    kBranch = 'b',
    kJump = 'j', // to an address in a register: the walk ends there
    kMessage = 'm',
    kBarrier = 'r',
    kInternal = 'i', // waits, clauses and modes
    kScalar = 's',
    kVector = 'v',
    kExport = 'e',
    kAttribute = 'p', // lds_param_load and lds_direct_load
    kSharedMemory = 'd',
    kImage = 't',
    kBuffer = 'g',
};

constexpr int kCounters = 4; // vector loads, vector stores, scalar loads and messages, exports
constexpr int kNone = -1;

// The program registers come in two halves. The high one is the same for all shaders of a capture and is not
// written for every stage, so a program is looked up by the low one.
constexpr uint64_t kProgramMask = (uint64_t{1} << 40) - 1;

struct Instruction
{
    uint64_t address = 0;
    int next = kNone;
    int jump = kNone;
    char kind = 0;
    int counter = kNone;                   // the counter it raises
    std::array<int, kCounters> wait_until{}; // how many may be left, kNone: does not wait for this counter
    bool waits = false;
};

enum Stage
{
    kPixel,
    kGeometry,
    kCompute,
    kStages,
};

struct Program
{
    int first = kNone;
    int stage = kNone;
};

struct Shaders
{
    std::vector<Instruction> instructions;
    std::unordered_map<uint64_t, int> at;
    std::unordered_map<uint64_t, int> program_at;
    std::vector<Program> programs;
};

Shaders read_table(const char *path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error(std::string("cannot read ") + path);
    Shaders shaders;
    std::vector<std::array<uint64_t, 2>> targets; // next and jump address
    std::string line;
    while (std::getline(file, line))
    {
        std::istringstream fields(line);
        std::string type;
        fields >> type;
        if (type == "I")
        {
            Instruction instruction;
            uint64_t next = 0, jump = 0;
            fields >> std::hex >> instruction.address >> next >> jump >> std::dec >> instruction.kind >>
                instruction.counter;
            for (int &left : instruction.wait_until)
            {
                fields >> left;
                instruction.waits |= left != kNone;
            }
            if (fields && next > instruction.address && instruction.counter >= kNone && instruction.counter < kCounters)
            {
                shaders.at[instruction.address] = static_cast<int>(shaders.instructions.size());
                shaders.instructions.push_back(instruction);
                targets.push_back({next, jump});
                continue;
            }
        }
        else if (type == "P")
        {
            uint64_t address = 0;
            Program program;
            fields >> std::hex >> address >> std::dec >> program.stage;
            const auto first = shaders.at.find(address);
            if (fields && first != shaders.at.end() && program.stage >= 0 && program.stage < kStages)
            {
                program.first = first->second;
                shaders.program_at[address & kProgramMask] = static_cast<int>(shaders.programs.size());
                shaders.programs.push_back(program);
                continue;
            }
        }
        throw std::runtime_error("bad line in the table: " + line);
    }
    const auto find = [&](uint64_t address)
    {
        const auto found = shaders.at.find(address);
        return address && found != shaders.at.end() ? found->second : kNone;
    };
    for (size_t i = 0; i < targets.size(); ++i)
    {
        shaders.instructions[i].next = find(targets[i][0]);
        shaders.instructions[i].jump = find(targets[i][1]);
    }
    return shaders;
}

// ---- waves ------------------------------------------------------------------------------------------------------

struct Step
{
    int64_t time = 0;
    uint64_t vector_before = 0; // vector instructions of this SIMD up to here, this one not counted
    uint64_t vector_after = 0;  // the same with this one
    Packet packet = Packet::Unknown;
    uint8_t code = 0; // of an instruction packet
};

struct Wave
{
    bool running = false;
    int64_t start = 0;
    int stage = kNone;
    unsigned raw_type = 0;
    unsigned simd_id = 0;
    unsigned threads = 0;
    std::vector<Step> steps;
    std::vector<int> candidates;
};

// One fixed 32-byte record per wave when --waves is given: start and end stream time (end -1: never ended),
// program address (0: not followed or not placed), then simd | type << 16 | threads << 24.
constexpr size_t kWaveRecordWords = 4;

// Codes of an instruction packet.
constexpr uint8_t kCodeScalar = 0x00;
constexpr uint8_t kCodeConstantLoad = 0x01;
constexpr uint8_t kCodeConstantLoadWide = 0x02;
constexpr uint8_t kCodeJumpTaken = 0x03;
constexpr uint8_t kCodeJumpNotTaken = 0x04;
constexpr uint8_t kCodeJumpRegister = 0x05;
constexpr uint8_t kCodeScalarOther = 0x07;
constexpr uint8_t kCodeMessage = 0x09;
constexpr uint8_t kCodeVectorFirst = 0x0a;
constexpr uint8_t kCodeVectorLast = 0x12;
constexpr uint8_t kCodeBarrier = 0x13;
constexpr uint8_t kCodeExportFirst = 0x14;
constexpr uint8_t kCodeExportLast = 0x15;
constexpr uint8_t kCodeWaveMarkFirst = 0x16; // no instruction: the start of a pixel wave
constexpr uint8_t kCodeWaveMarkLast = 0x19;
constexpr uint8_t kCodeMemoryFirst = 0x1c;
constexpr uint8_t kCodeMemoryLast = 0x4e;
constexpr uint8_t kCodeOtherSimdFirst = 0x50; // memory instructions of the other SIMD
constexpr uint8_t kCodeOtherSimdLast = 0x66;
constexpr uint8_t kCodeAttributeFirst = 0x6e;
constexpr uint8_t kCodeAttributeLast = 0x6f;
constexpr uint8_t kCodeScalarSaveMask = 0x72;
constexpr uint8_t kCodeVectorCompareFirst = 0x73; // vector compares that also set the mask
constexpr uint8_t kCodeVectorCompareLast = 0x74;

bool within(uint8_t code, uint8_t first, uint8_t last)
{
    return code >= first && code <= last;
}

bool is_vector(const Step &step)
{
    if (step.packet != Packet::Instruction)
        return step.packet == Packet::Vector;
    return within(step.code, kCodeVectorFirst, kCodeVectorLast) ||
           within(step.code, kCodeVectorCompareFirst, kCodeVectorCompareLast);
}

// Is this code no instruction of a wave on this SIMD?
bool is_foreign(uint8_t code)
{
    return within(code, kCodeWaveMarkFirst, kCodeWaveMarkLast) || within(code, kCodeOtherSimdFirst, kCodeOtherSimdLast);
}

// Can this instruction leave this packet?
bool can_leave(char kind, const Step &step)
{
    if (step.packet == Packet::Vector)
        return kind == kVector;
    if (step.packet != Packet::Instruction) // immediate; also a vector or memory instruction with no thread left
        return kind && std::strchr("irvtgdp", kind);
    const uint8_t code = step.code;
    if (code == kCodeScalar || code == kCodeScalarOther || code == kCodeScalarSaveMask)
        return kind == kScalar;
    if (code == kCodeConstantLoad || code == kCodeConstantLoadWide)
        return kind == kConstant;
    if (code == kCodeJumpTaken || code == kCodeJumpNotTaken)
        return kind == kBranch;
    if (code == kCodeJumpRegister)
        return kind == kJump;
    if (code == kCodeMessage)
        return kind == kMessage;
    if (is_vector(step))
        return kind == kVector;
    if (code == kCodeBarrier)
        return kind == kBarrier;
    if (within(code, kCodeExportFirst, kCodeExportLast))
        return kind == kExport;
    if (within(code, kCodeAttributeFirst, kCodeAttributeLast))
        return kind == kAttribute;
    if (within(code, kCodeMemoryFirst, kCodeMemoryLast))
        return kind == kImage || kind == kBuffer || kind == kSharedMemory;
    return false;
}

struct Cost
{
    uint64_t hits = 0;
    int64_t cycles = 0;
    uint64_t vector_meanwhile = 0; // vector instructions other waves of the SIMD issued in those cycles
    uint64_t taken = 0;            // branches
    uint64_t empty = 0;            // vector or memory instructions with no thread left
};

struct ProgramCost
{
    uint64_t waves = 0;
    uint64_t threads = 0;
    int64_t cycles = 0;
    uint64_t packets = 0;
    uint64_t ambiguous = 0; // waves that also fit another recent program
    uint64_t vector_meanwhile = 0;
};

// Waves of one program grouped by every conditional branch outcome at its first visit, in execution order.
struct PathGroup
{
    uint64_t waves = 0;
    int64_t cycles = 0;
    uint64_t packets = 0;
};

struct JumpKey
{
    int program = kNone;
    int instruction = kNone;
    bool taken = false;

    bool operator<(const JumpKey &other) const
    {
        if (program != other.program)
            return program < other.program;
        if (instruction != other.instruction)
            return instruction < other.instruction;
        return taken < other.taken;
    }
};

struct JumpOutcome
{
    uint64_t waves = 0;
    int64_t cycles = 0;
    uint64_t packets = 0;
    uint64_t rest_packets = 0;
    int64_t rest_cycles = 0;
};

struct WaitCost
{
    uint64_t hits = 0;
    int64_t cycles = 0;
};

// Which waves of the stream are reported: those of one SIMD.
struct TracedSimd
{
    unsigned array = 0;
    unsigned group = 0;
    unsigned simd = 0;
};

constexpr int kSlots = 32;
constexpr int kSimdCount = 64; // 2 arrays x 8 groups x 4 SIMDs, the most the header fields can name
constexpr int kMaskSlots = 16;
constexpr size_t kRecentPrograms = 6; // of one stage: the waves lag behind the registers

class Walker
{
public:
    Walker(const Shaders &shaders, bool print_markers, std::FILE *waves_file, bool paths, bool draws)
        : shaders_(shaders), print_markers_(print_markers), waves_file_(waves_file), paths_(paths), draws_(draws),
          branch_seen_(shaders.instructions.size(), 0)
    {
    }

    void run(Reader &reader)
    {
        while (reader.next())
        {
            const uint64_t raw = reader.raw;
            switch (reader.packet)
            {
            case Packet::Unknown:
                ++unknown_;
                break;
            case Packet::Header:
                simd_ = {static_cast<unsigned>(bits(raw, 19, 20)), static_cast<unsigned>(bits(raw, 15, 18)),
                         static_cast<unsigned>(bits(raw, 13, 15))};
                break;
            case Packet::Timestamp:
                if (waves_file_)
                    std::printf("C\t%lld\t%llu\n", static_cast<long long>(reader.time), count(bits(raw, 12, 48)));
                break;
            case Packet::Register:
                now_ = reader.time;
                set_register(static_cast<uint32_t>(bits(raw, 16, 32)), static_cast<uint32_t>(raw >> 32));
                break;
            case Packet::WaveStart:
            {
                const uint64_t array = bits(raw, 7, 8), simd = bits(raw, 8, 10), group = bits(raw, 10, 13);
                const uint64_t slot = bits(raw, 13, 18);
                if (is_traced(array, simd, group))
                    start(slot, raw, reader.time);
                else if (waves_file_)
                    start_other(simd_id(array, group, simd), slot, raw, reader.time);
                break;
            }
            case Packet::WaveEnd:
            {
                const uint64_t array = bits(raw, 8, 9), simd = bits(raw, 9, 11), group = bits(raw, 11, 14);
                const uint64_t slot = bits(raw, 15, 20);
                const unsigned id = simd_id(array, group, simd);
                if (is_traced(array, simd, group))
                {
                    if (waves_file_ && !waves_[slot].running)
                        orphan_end(id, slot, reader.time);
                    finish(waves_[slot], reader.time, true);
                }
                else if (waves_file_)
                {
                    end_other(id, slot, reader.time);
                }
                break;
            }
            case Packet::Instruction:
            {
                const auto code = static_cast<uint8_t>(bits(raw, 13, 20));
                if (!is_foreign(code))
                    add(bits(raw, 8, 13), Packet::Instruction, code, reader.time);
                break;
            }
            case Packet::Vector:
                add(bits(raw, 7, 12), Packet::Vector, 0, reader.time);
                break;
            case Packet::Immediate:
                add(bits(raw, 7, 12), Packet::Immediate, 0, reader.time);
                break;
            case Packet::ImmediateMask:
                for (int slot = 0; slot < kMaskSlots; ++slot)
                    if (bits(raw, 8 + slot, 9 + slot))
                        add(slot, Packet::ImmediateMask, 0, reader.time);
                break;
            case Packet::Other:
            {
                // Event 0x61 only, without the capture's own trace start, stop and finish events. The 0xe1 packets
                // are events of the capture's markers themselves, not front-end work.
                const uint64_t event_type = (raw >> 18) & 0x3f;
                if (waves_file_ && (raw & 0xff) == 0x61 && event_type != 51 && event_type != 52 && event_type != 55)
                    std::printf("V\t%lld\t%02llx\n", static_cast<long long>(reader.time), count(raw & 0xff));
                break;
            }
            default:
                break;
            }
        }
        for (Wave &wave : waves_)
            finish(wave, reader.time, false);
        if (waves_file_)
        {
            for (size_t index = 0; index < other_waves_.size(); ++index)
            {
                OtherWave &wave = other_waves_[index];
                if (wave.running)
                {
                    write_wave(wave.start, -1, 0, static_cast<unsigned>(index / kSlots), wave.raw_type,
                               wave.threads);
                    wave.running = false;
                }
            }
        }
        length_ = reader.time;
    }

    // S  name  value
    // P  address  waves  threads  cycles  packets  ambiguous  vector_meanwhile
    // I  program  address  hits  cycles  vector_meanwhile  taken  empty
    // W  program  wait  waited_for  hits  cycles
    // With --markers, printed while reading:
    // M  marker  user_data_register  value
    // M  program  stage  address                           (0: a shader that is not in the table)
    // With --waves, printed while reading:
    // V  time  61                                          (front-end events, without the trace's own)
    // F  time  event type                                  (writes of the event register, 0xff)
    // With --draws, printed while reading:
    // N  time  register  value
    void print_results() const
    {
        std::printf("S\tlength\t%lld\nS\tunknown\t%llu\nS\tpackets\t%llu\nS\tplaced_packets\t%llu\nS\torphans\t%llu\n",
                    static_cast<long long>(length_), count(unknown_), count(packets_), count(placed_packets_),
                    count(orphans_));
        std::printf("S\twaves\t%llu\nS\tplaced_waves\t%llu\nS\tunplaced_cycles\t%lld\nS\tvector\t%llu\n",
                    count(waves_seen_), count(waves_placed_), static_cast<long long>(unplaced_cycles_), count(vector_));
        const auto address = [&](int instruction)
        { return count(instruction == kNone ? 0 : shaders_.instructions[instruction].address); };
        for (const auto &[program, cost] : programs_)
            std::printf("P\t%llx\t%llu\t%llu\t%lld\t%llu\t%llu\t%llu\n", address(program), count(cost.waves),
                        count(cost.threads), static_cast<long long>(cost.cycles), count(cost.packets),
                        count(cost.ambiguous), count(cost.vector_meanwhile));
        for (const auto &[key, cost] : instructions_)
            std::printf("I\t%llx\t%llx\t%llu\t%lld\t%llu\t%llu\t%llu\n", address(key[0]), address(key[1]),
                        count(cost.hits), static_cast<long long>(cost.cycles), count(cost.vector_meanwhile),
                        count(cost.taken), count(cost.empty));
        for (const auto &[key, cost] : waits_)
            std::printf("W\t%llx\t%llx\t%llx\t%llu\t%lld\n", address(key[0]), address(key[1]), address(key[2]),
                        count(cost.hits), static_cast<long long>(cost.cycles));
        if (paths_)
            print_paths();
    }

private:
    // An instruction that raised a counter, and which of the wave's steps it was.
    struct Open
    {
        size_t step = 0;
        int instruction = kNone;
    };

    struct OtherWave
    {
        bool running = false;
        int64_t start = 0;
        unsigned raw_type = 0;
        unsigned threads = 0;
    };

    static unsigned long long count(uint64_t value)
    {
        return value;
    }

    static unsigned simd_id(uint64_t array, uint64_t group, uint64_t simd)
    {
        return static_cast<unsigned>((array << 5) | (group << 2) | simd);
    }

    bool is_traced(uint64_t array, uint64_t simd, uint64_t group) const
    {
        return array == simd_.array && simd == simd_.simd && group == simd_.group;
    }

    void write_wave(int64_t start, int64_t end, uint64_t program, unsigned simd, unsigned type, unsigned threads)
    {
        if (!waves_file_)
            return;
        const uint64_t record[kWaveRecordWords] = {
            static_cast<uint64_t>(start),
            static_cast<uint64_t>(end),
            program,
            (static_cast<uint64_t>(simd) & 0xffffu) | ((static_cast<uint64_t>(type) & 0xffu) << 16) |
                ((static_cast<uint64_t>(threads) & 0xffu) << 24),
        };
        if (std::fwrite(record, sizeof record, 1, waves_file_) != 1)
            throw std::runtime_error("cannot write the waves file");
    }

    void orphan_end(unsigned simd, uint64_t slot, int64_t time)
    {
        std::printf("E\t%u\t%llu\t%lld\n", simd, count(slot), static_cast<long long>(time));
    }

    void start_other(unsigned simd, uint64_t slot, uint64_t raw, int64_t time)
    {
        OtherWave &wave = other_waves_[simd * kSlots + slot];
        if (wave.running)
            write_wave(wave.start, -1, 0, simd, wave.raw_type, wave.threads);
        wave.running = true;
        wave.start = time;
        wave.raw_type = static_cast<unsigned>(bits(raw, 18, 21));
        wave.threads = static_cast<unsigned>(bits(raw, 25, 32));
    }

    void end_other(unsigned simd, uint64_t slot, int64_t time)
    {
        OtherWave &wave = other_waves_[simd * kSlots + slot];
        if (!wave.running)
        {
            orphan_end(simd, slot, time);
            return;
        }
        write_wave(wave.start, time, 0, simd, wave.raw_type, wave.threads);
        wave.running = false;
    }

    void set_register(uint32_t reg, uint32_t value)
    {
        constexpr uint32_t kPixelProgram = 0x2c08, kGeometryProgram = 0x2cc8, kComputeProgram = 0x2e0c;
        constexpr uint32_t kUserData2 = 0xc342, kUserData3 = 0xc343;
        constexpr uint32_t kWindowScissorBr = 0xa082, kViewportScissorTl = 0xa094, kViewportScissorBr = 0xa095;
        constexpr uint32_t kNumIndices = 0xc24c, kNumInstances = 0xc24d;
        constexpr unsigned kProgramShift = 8; // the registers hold the address without its lowest bits
        if (paths_ && (reg == kWindowScissorBr || reg == kViewportScissorTl || reg == kViewportScissorBr))
            std::printf("T\t%lld\t%x\t%x\n", static_cast<long long>(now_), reg, value);
        if (draws_ && (reg == kNumIndices || reg == kNumInstances))
            std::printf("N\t%lld\t%x\t%x\n", static_cast<long long>(now_), reg, value);
        // The low six bits of the event register name the front-end event.
        if (waves_file_ && reg == 0xff)
            std::printf("F\t%lld\t%u\n", static_cast<long long>(now_), value & 0x3f);
        if (print_markers_ && (reg == kUserData2 || reg == kUserData3))
        {
            std::printf("M\tmarker\t%u\t%x", reg == kUserData2 ? 2u : 3u, value);
            if (waves_file_)
                std::printf("\t%lld", static_cast<long long>(now_));
            std::printf("\n");
        }
        const int stage = reg == kPixelProgram      ? kPixel
                          : reg == kGeometryProgram ? kGeometry
                          : reg == kComputeProgram  ? kCompute
                                                    : kNone;
        if (stage == kNone)
            return;
        const uint64_t entry = uint64_t{value} << kProgramShift;
        const auto found = shaders_.program_at.find(entry & kProgramMask);
        const Program *program = found == shaders_.program_at.end() ? nullptr : &shaders_.programs[found->second];
        if (program && program->stage != stage)
            program = nullptr;
        if (print_markers_)
        {
            std::printf("M\tprogram\t%d\t%llx", stage,
                        count(program ? shaders_.instructions[program->first].address : 0));
            if (waves_file_)
                std::printf("\t%lld", static_cast<long long>(now_));
            std::printf("\n");
        }
        if (!program)
            return;
        auto &recent = recent_[stage];
        recent.erase(std::remove(recent.begin(), recent.end(), program->first), recent.end());
        recent.push_front(program->first);
        if (recent.size() > kRecentPrograms)
            recent.pop_back();
    }

    void start(uint64_t slot, uint64_t raw, int64_t time)
    {
        Wave &wave = waves_[slot];
        finish(wave, time, false);
        const uint64_t type = bits(raw, 18, 21);
        wave.running = true;
        wave.start = time;
        wave.raw_type = static_cast<unsigned>(type);
        wave.simd_id = simd_id(simd_.array, simd_.group, simd_.simd);
        wave.stage = type == 2 ? kGeometry : type == 6 ? kCompute : type == 0 || type == 7 ? kPixel : kNone;
        wave.threads = static_cast<unsigned>(bits(raw, 25, 32));
        wave.steps.clear();
        wave.candidates.clear();
        if (wave.stage != kNone)
            wave.candidates.assign(recent_[wave.stage].begin(), recent_[wave.stage].end());
    }

    void add(uint64_t slot, Packet packet, uint8_t code, int64_t time)
    {
        Step step;
        step.time = time;
        step.packet = packet;
        step.code = code;
        step.vector_before = vector_;
        vector_ += is_vector(step);
        step.vector_after = vector_;
        if (waves_[slot].running)
            waves_[slot].steps.push_back(step);
        else
            ++orphans_;
    }

    int skip_silent(int instruction) const
    {
        // The next instruction always has a higher address (read_table), so this ends.
        while (instruction != kNone && shaders_.instructions[instruction].kind == kSilent)
            instruction = shaders_.instructions[instruction].next;
        return instruction;
    }

    // The instructions of the wave if this program can have left all its packets, else false.
    bool walk(const Wave &wave, int first, bool ended, std::vector<int> &path) const
    {
        path.clear();
        int at = first;
        for (const Step &step : wave.steps)
        {
            at = skip_silent(at);
            if (at == kNone || !can_leave(shaders_.instructions[at].kind, step))
                return false;
            path.push_back(at);
            const Instruction &instruction = shaders_.instructions[at];
            const bool taken = step.packet == Packet::Instruction && step.code == kCodeJumpTaken;
            at = taken ? instruction.jump : instruction.next;
        }
        at = skip_silent(at);
        return !ended || (at != kNone && shaders_.instructions[at].kind == kEnd);
    }

    void finish(Wave &wave, int64_t time, bool ended)
    {
        if (!wave.running)
            return;
        wave.running = false;
        ++waves_seen_;
        packets_ += wave.steps.size();
        int program = kNone;
        bool ambiguous = false;
        for (int candidate : wave.candidates)
        {
            if (!walk(wave, candidate, ended, program == kNone ? path_ : other_path_))
                continue;
            if (program != kNone)
            {
                ambiguous = true;
                break;
            }
            program = candidate; // the latest one: the list begins with it
        }
        if (program == kNone || wave.steps.empty())
        {
            write_wave(wave.start, ended ? time : -1, 0, wave.simd_id, wave.raw_type, wave.threads);
            unplaced_cycles_ += time - wave.start;
            return;
        }
        ++waves_placed_;
        write_wave(wave.start, ended ? time : -1, ended ? shaders_.instructions[program].address : 0, wave.simd_id,
                   wave.raw_type, wave.threads);
        placed_packets_ += wave.steps.size();
        ProgramCost &cost = programs_[program];
        ++cost.waves;
        cost.threads += wave.threads;
        cost.cycles += time - wave.start;
        cost.packets += wave.steps.size();
        cost.ambiguous += ambiguous;
        if (paths_)
            record_path(wave, program, time);
        charge(wave, program, cost);
    }

    void record_path(const Wave &wave, int program, int64_t time)
    {
        ++branch_epoch_;
        if (branch_epoch_ == 0)
        {
            std::fill(branch_seen_.begin(), branch_seen_.end(), 0);
            branch_epoch_ = 1;
        }
        const uint64_t wave_packets = wave.steps.size();
        const int64_t wave_cycles = time - wave.start;
        std::vector<std::pair<int, bool>> key;
        for (size_t i = 0; i < wave.steps.size(); ++i)
        {
            const int instruction = path_[i];
            if (shaders_.instructions[instruction].kind != kBranch)
                continue;
            if (branch_seen_[instruction] == branch_epoch_)
                continue;
            branch_seen_[instruction] = branch_epoch_;
            const Step &step = wave.steps[i];
            const bool taken = step.packet == Packet::Instruction && step.code == kCodeJumpTaken;
            key.push_back({instruction, taken});
            JumpOutcome &outcome = jump_outcomes_[{program, instruction, taken}];
            ++outcome.waves;
            outcome.cycles += wave_cycles;
            outcome.packets += wave_packets;
            outcome.rest_packets += wave_packets - 1 - i;
            outcome.rest_cycles += time - step.time;
        }
        PathGroup &group = path_groups_[program][key];
        ++group.waves;
        group.cycles += wave_cycles;
        group.packets += wave_packets;
    }

    void print_paths() const
    {
        // G  program  waves  cycles  packets  first-visit branch outcomes (address:taken,...)
        // J  program  jump  taken  waves  cycles  packets  remaining_packets  remaining_cycles
        const auto program_address = [&](int program)
        { return count(shaders_.instructions[program].address); };
        for (const auto &[program, groups] : path_groups_)
        {
            for (const auto &[key, cost] : groups)
            {
                std::printf("G\t%llx\t%llu\t%lld\t%llu\t", program_address(program), count(cost.waves),
                            static_cast<long long>(cost.cycles), count(cost.packets));
                for (size_t i = 0; i < key.size(); ++i)
                {
                    if (i)
                        std::printf(",");
                    std::printf("%llx:%d", count(shaders_.instructions[key[i].first].address),
                                key[i].second ? 1 : 0);
                }
                std::printf("\n");
            }
        }
        for (const auto &[key, cost] : jump_outcomes_)
        {
            std::printf("J\t%llx\t%llx\t%d\t%llu\t%lld\t%llu\t%llu\t%lld\n", program_address(key.program),
                        count(shaders_.instructions[key.instruction].address), key.taken ? 1 : 0,
                        count(cost.waves), static_cast<long long>(cost.cycles), count(cost.packets),
                        count(cost.rest_packets), static_cast<long long>(cost.rest_cycles));
        }
    }

    void charge(const Wave &wave, int program, ProgramCost &total)
    {
        std::array<std::deque<Open>, kCounters> open; // not yet waited for
        int64_t before = wave.start;
        uint64_t vector_before = wave.steps.front().vector_before; // nothing is known of the time before it
        for (size_t i = 0; i < wave.steps.size(); ++i)
        {
            const Step &step = wave.steps[i];
            const Instruction &instruction = shaders_.instructions[path_[i]];
            const int64_t cycles = step.time - before;
            Cost &cost = instructions_[{program, path_[i]}];
            ++cost.hits;
            cost.cycles += cycles;
            cost.vector_meanwhile += step.vector_before - vector_before;
            total.vector_meanwhile += step.vector_before - vector_before;
            cost.taken += step.packet == Packet::Instruction && step.code == kCodeJumpTaken;
            // A vector or memory instruction with no thread left is not carried out and leaves nothing to wait for.
            const bool skipped = (step.packet == Packet::Immediate || step.packet == Packet::ImmediateMask) &&
                                 instruction.kind != kInternal && instruction.kind != kBarrier;
            cost.empty += skipped;
            if (instruction.waits)
                wait(instruction, program, path_[i], cycles, open);
            if (instruction.counter != kNone && !skipped)
                open[instruction.counter].push_back({i, path_[i]});
            before = step.time;
            vector_before = step.vector_after;
        }
    }

    // The cycles go to the last issued of the instructions the wait may not leave open. With more than one counter
    // another of them may have been the slowest; the stream does not say.
    void wait(const Instruction &instruction, int program, int index, int64_t cycles,
              std::array<std::deque<Open>, kCounters> &open)
    {
        Open target;
        for (int counter = 0; counter < kCounters; ++counter)
        {
            const int left = instruction.wait_until[counter];
            auto &queue = open[counter];
            if (left == kNone || queue.size() <= static_cast<size_t>(left))
                continue;
            const size_t done = queue.size() - left;
            if (target.instruction == kNone || queue[done - 1].step > target.step)
                target = queue[done - 1];
            queue.erase(queue.begin(), queue.begin() + static_cast<std::ptrdiff_t>(done));
        }
        WaitCost &cost = waits_[{program, index, target.instruction}];
        ++cost.hits;
        cost.cycles += cycles;
    }

    const Shaders &shaders_;
    bool print_markers_;
    std::FILE *waves_file_;
    bool paths_;
    bool draws_;
    std::vector<uint32_t> branch_seen_;
    uint32_t branch_epoch_ = 0;
    TracedSimd simd_;
    int64_t now_ = 0;
    std::array<Wave, kSlots> waves_;
    std::array<OtherWave, kSimdCount * kSlots> other_waves_{};
    std::array<std::deque<int>, kStages> recent_;
    std::vector<int> path_, other_path_;
    std::map<int, ProgramCost> programs_;
    std::map<std::array<int, 2>, Cost> instructions_;
    std::map<std::array<int, 3>, WaitCost> waits_;
    std::map<int, std::map<std::vector<std::pair<int, bool>>, PathGroup>> path_groups_;
    std::map<JumpKey, JumpOutcome> jump_outcomes_;
    uint64_t unknown_ = 0, packets_ = 0, placed_packets_ = 0, orphans_ = 0, waves_seen_ = 0, waves_placed_ = 0;
    uint64_t vector_ = 0;
    int64_t unplaced_cycles_ = 0, length_ = 0;
};

std::vector<uint8_t> read_part(const char *path, uint64_t offset, uint64_t size)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error(std::string("cannot read ") + path);
    const auto length = static_cast<uint64_t>(file.tellg());
    if (offset > length || size > length - offset)
        throw std::runtime_error("the stream lies outside the file");
    std::vector<uint8_t> data(size);
    file.seekg(static_cast<std::streamoff>(offset));
    if (!file.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size)))
        throw std::runtime_error("the stream cannot be read whole");
    return data;
}

} // namespace

int main(int argc, char **argv)
{
    constexpr int kArguments = 5;
    if (argc < kArguments)
    {
        std::cerr << "usage: sqtt-hot TABLE FILE OFFSET SIZE [--markers] [--waves FILE] [--paths] [--draws]\n";
        return 2;
    }
    bool markers = false;
    bool paths = false;
    bool draws = false;
    std::string waves_path;
    for (int index = kArguments; index < argc; ++index)
    {
        const std::string option = argv[index];
        if (option == "--markers")
            markers = true;
        else if (option == "--paths")
            paths = true;
        else if (option == "--draws")
            draws = true;
        else if (option == "--waves" && index + 1 < argc)
            waves_path = argv[++index];
        else
        {
            std::cerr << "usage: sqtt-hot TABLE FILE OFFSET SIZE [--markers] [--waves FILE] [--paths] [--draws]\n";
            return 2;
        }
    }
    std::FILE *waves_file = nullptr;
    try
    {
        const Shaders shaders = read_table(argv[1]);
        Reader reader(read_part(argv[2], std::stoull(argv[3]), std::stoull(argv[4])));
        if (!waves_path.empty())
        {
            waves_file = std::fopen(waves_path.c_str(), "wb");
            if (!waves_file)
                throw std::runtime_error("cannot write " + waves_path);
        }
        Walker walker(shaders, markers, waves_file, paths, draws);
        walker.run(reader);
        if (waves_file && std::fclose(waves_file) != 0)
        {
            waves_file = nullptr;
            throw std::runtime_error("cannot finish " + waves_path);
        }
        waves_file = nullptr;
        walker.print_results();
    }
    catch (const std::exception &error)
    {
        if (waves_file)
            std::fclose(waves_file);
        std::cerr << "sqtt-hot: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
