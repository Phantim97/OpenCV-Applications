#pragma once
#include <cstdint>
#include <istream>

namespace mnist
{
	constexpr std::uint32_t image_magic = 2051;
	constexpr std::uint32_t label_magic = 2049;

	//IDX files store every number big-endian: most significant byte first.
	//Building the number from its bytes gives the right value on any machine, so no swap is needed.
	inline std::uint32_t read_u32_be(std::istream& in)
	{
		unsigned char b[4] = {0, 0, 0, 0};
		in.read(reinterpret_cast<char*>(b), 4);
		return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) | (std::uint32_t(b[2]) << 8) | std::uint32_t(b[3]);
	}
}
