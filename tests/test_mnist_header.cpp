#include <sstream>
#include <string>

#include "mnist_header.h"
#include "test.h"

// Bytes exactly as they start the real MNIST files (big-endian).
static std::string bytes(std::initializer_list<int> list)
{
	std::string s;
	for (const int b : list)
	{
		s.push_back(static_cast<char>(b));
	}
	return s;
}

TEST(reads_label_file_header)
{
	// train-labels-idx1-ubyte: magic 2049, then 60,000 labels
	std::istringstream in(bytes({0x00, 0x00, 0x08, 0x01, 0x00, 0x00, 0xEA, 0x60}));
	CHECK(mnist::read_u32_be(in) == mnist::label_magic);
	CHECK(mnist::read_u32_be(in) == 60000);
}

TEST(reads_image_file_header)
{
	// train-images-idx3-ubyte: magic 2051, 60,000 images of 28 x 28
	std::istringstream in(bytes({0x00, 0x00, 0x08, 0x03, 0x00, 0x00, 0xEA, 0x60,
	                             0x00, 0x00, 0x00, 0x1C, 0x00, 0x00, 0x00, 0x1C}));
	CHECK(mnist::read_u32_be(in) == mnist::image_magic);
	CHECK(mnist::read_u32_be(in) == 60000);
	CHECK(mnist::read_u32_be(in) == 28);
	CHECK(mnist::read_u32_be(in) == 28);
}

TEST(test_set_count)
{
	// t10k files hold 10,000 items
	std::istringstream in(bytes({0x00, 0x00, 0x27, 0x10}));
	CHECK(mnist::read_u32_be(in) == 10000);
}

TEST(high_bytes_do_not_sign_extend)
{
	// char may be signed: 0xFF must not turn into -1 and spill into the other bytes.
	std::istringstream in(bytes({0xFF, 0x80, 0x01, 0xFE}));
	CHECK(mnist::read_u32_be(in) == 0xFF8001FEu);
}

TEST(reading_raw_bytes_on_this_machine_is_wrong)
{
	// What the old label loader did: copy the 4 bytes straight into an int.
	// On a little-endian PC this gives 17,301,504, not 2049, so the magic check always failed.
	const std::string header = bytes({0x00, 0x00, 0x08, 0x01});
	std::uint32_t raw = 0;
	header.copy(reinterpret_cast<char*>(&raw), 4);
	const std::uint32_t one = 1;
	const bool little_endian = *reinterpret_cast<const unsigned char*>(&one) == 1;
	if (little_endian)
	{
		CHECK(raw == 17301504u);
		CHECK(raw != mnist::label_magic);
	}
}

int main()
{
	return run_all();
}
