/**
 * @file        barrier.hpp
 * @author      Borko Bošković (borko.boskovic@um.si)
 * @copyright   (c) 2026
 *
 * This file is part of Scalable Stochastic Computing Environment.
 *
 * Scalable Stochastic Computing Environment is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 3 as published by the Free Software
 * Foundation.
 *
 * Scalable Stochastic Computing Environment is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 * PARTICULAR PURPOSE. See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef SSCE_CORE_BARRIER_H
#define SSCE_CORE_BARRIER_H

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>

namespace ssce::core {
/**
 * @brief Exception thrown when a barrier is broken (e.g., due to an error in one of the threads) to
 * unblock waiting threads.
 */
class barrier_exception final : public std::exception {
  public:
    /**
     * @brief Get the error message associated with the barrier exception.
     * @return A C-style string describing the error.
     */
    const char *what() const noexcept override { return "worker synchronization aborted"; }
};

/**
 *  @brief A reusable barrier synchronization primitive that allows a group of threads to wait for
 * each other at a common synchronization point. The barrier can be reset with a new number of
 * participants and can be broken to unblock waiting threads in case of errors.
 */
class barrier final {
  public:
    /**
     *  @brief Reset the barrier with a new number of participants. This will unblock any currently
     * waiting threads and start a new generation of synchronization. If the barrier was previously
     * broken, it will be reset to a non-broken state.
     * @param participants The number of threads that must call `arrive_and_wait()` before they are
     * all unblocked and the barrier is reset for the next generation.
     */
    void reset(const size_t participants) {
        std::lock_guard lock(m_);
        participants_ = participants;
        remaining_ = participants;
        generation_ = 0;
        broken_ = false;
    }

    /**
     * @brief Arrive at the barrier and wait until all participants have arrived. If the calling
     * thread is the last to arrive, it will unblock all waiting threads and reset the barrier for
     * the next generation. If the barrier is broken while waiting, the function will return false
     * to indicate that synchronization was aborted.
     * @return  True if the thread was successfully synchronized with the others, false if the
     * barrier was broken while waiting.
     */
    bool arrive_and_wait() {
        std::unique_lock lock(m_);
        if (broken_)
            return false;
        const size_t gen = generation_;
        if (--remaining_ == 0) {
            remaining_ = participants_;
            ++generation_;
            cv_.notify_all();
            return true;
        }
        cv_.wait(lock, [&] { return broken_ || generation_ != gen; });
        return !broken_;
    }

    /**
     * @brief Break the barrier to unblock all waiting threads. This should be called when an error
     * occurs in one of the threads to ensure that they do not remain blocked indefinitely. Once the
     * barrier is broken, any threads that call `arrive_and_wait()` will immediately return false
     * until the barrier is reset with a new number of participants.
     */
    void break_barrier() {
        std::lock_guard lock(m_);
        if (broken_)
            return;
        broken_ = true;
        ++generation_;
        cv_.notify_all();
    }

  private:
    std::mutex m_; //> Mutex to protect access to the barrier state.
    std::condition_variable
        cv_; //> Condition variable used to block and wake up threads waiting at the barrier.
    size_t participants_{
        0}; //> Number of threads that must arrive at the barrier before they are unblocked.
    size_t remaining_{
        0}; //> Number of threads still expected to arrive at the barrier in the current generation.
    size_t generation_{0}; //> Generation counter to distinguish between different rounds of
                           //synchronization and prevent spurious wakeups.
    bool broken_{false}; //>  Flag indicating whether the barrier is currently broken, which causes
                         //waiting threads to unblock and return false.
};
} // namespace ssce::core

#endif // SSCE_CORE_BARRIER_H
